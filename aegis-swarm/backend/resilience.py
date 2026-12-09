"""Production resilience primitives: Circuit Breaker, Async Retry, and Rate Limiter."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


class CircuitBreakerOpenError(RuntimeError):
    """Raised when an external dependency's circuit breaker is open."""


class CircuitBreaker:
    """Protects external API calls (OpenWeather, ORS, OpenAI) from cascading failures."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout_seconds
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if (time.monotonic() - self._opened_at) >= self.recovery_timeout:
            # Half-open: allow a probe request
            self._opened_at = None
            self._failures = max(0, self.failure_threshold - 1)
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.monotonic()

    def status(self) -> dict[str, object]:
        return {
            "name": self.name,
            "state": "open" if self.is_open else "closed",
            "consecutive_failures": self._failures,
        }


async def retry_async(
    func: Callable[[], Awaitable[T]],
    *,
    retries: int = 2,
    base_delay: float = 0.25,
    breaker: CircuitBreaker | None = None,
) -> T:
    """Execute an async callable with exponential backoff and optional circuit breaker."""
    if breaker is not None and breaker.is_open:
        raise CircuitBreakerOpenError(f"Circuit breaker '{breaker.name}' is open.")

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            result = await func()
            if breaker is not None:
                breaker.record_success()
            return result
        except Exception as exc:
            last_exc = exc
            if breaker is not None:
                breaker.record_failure()
                if breaker.is_open:
                    break
            if attempt < retries:
                await asyncio.sleep(base_delay * (2**attempt))

    assert last_exc is not None
    raise last_exc


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter for API protection."""

    def __init__(self, max_requests: int = 240, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        bucket = self._buckets.setdefault(client_key, deque())
        cutoff = now - self.window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False, 0
        bucket.append(now)
        return True, max(0, self.max_requests - len(bucket))
