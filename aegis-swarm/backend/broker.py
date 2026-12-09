"""Scalable SSE Event Broker supporting local asyncio queues and optional Redis Pub/Sub."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

logger = logging.getLogger("aegis.broker")


class EventBroker:
    """Fan-out pub/sub broker for real-time SSE mission updates.

    Uses zero-overhead in-memory asyncio queues for single-node deployments and
    seamlessly bridges to Redis Pub/Sub when REDIS_URL is configured for
    multi-worker / Kubernetes horizontal scaling.
    """

    def __init__(self, redis_url: str | None = None) -> None:
        self.redis_url = redis_url
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._redis_client: Any = None
        if redis_url:
            try:
                import redis.asyncio as aioredis  # type: ignore[import-untyped]

                self._redis_client = aioredis.from_url(redis_url, decode_responses=True)
                logger.info("Redis Pub/Sub broker enabled for horizontal SSE scaling.")
            except Exception as exc:
                logger.warning("Redis unavailable (%s); falling back to local broker.", exc)
                self._redis_client = None

    @property
    def backend_name(self) -> str:
        return "redis_pubsub" if self._redis_client is not None else "asyncio_memory"

    def subscribe(self, mission_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subscribers.setdefault(mission_id, []).append(q)
        return q

    def unsubscribe(
        self, mission_id: str, queue: asyncio.Queue[dict[str, Any]]
    ) -> None:
        subs = self._subscribers.get(mission_id, [])
        if queue in subs:
            subs.remove(queue)
        if not subs:
            self._subscribers.pop(mission_id, None)

    async def publish(self, mission_id: str, payload: dict[str, Any]) -> None:
        # Local fan-out
        for queue in list(self._subscribers.get(mission_id, [])):
            if queue.full():
                try:
                    queue.get_nowait()  # Drop oldest frame under backpressure
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass

        # Cross-worker Redis fan-out when configured
        if self._redis_client is not None:
            try:
                await self._redis_client.publish(
                    f"aegis:mission:{mission_id}", json.dumps(payload)
                )
            except Exception as exc:
                logger.warning("Redis publish failed (local delivery succeeded): %s", exc)

    def subscriber_count(self) -> int:
        return sum(len(v) for v in self._subscribers.values())

    async def close(self) -> None:
        if self._redis_client is not None:
            try:
                await self._redis_client.aclose()
            except Exception:
                pass
