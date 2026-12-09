"""Lightweight async-safe in-memory TTL cache for external API calls."""

from __future__ import annotations

import time
from typing import Generic, TypeVar

T = TypeVar("T")


class TTLCache(Generic[T]):
    """Simple TTL cache to prevent OpenWeather rate-limiting during live demos."""

    def __init__(self, ttl_seconds: int = 300) -> None:
        self._ttl = ttl_seconds
        self._store: dict[str, tuple[float, T]] = {}

    def get(self, key: str) -> T | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: T) -> None:
        self._store[key] = (time.monotonic() + self._ttl, value)

    def clear(self) -> None:
        self._store.clear()

    def size(self) -> int:
        now = time.monotonic()
        expired = [k for k, (exp, _) in self._store.items() if now > exp]
        for key in expired:
            self._store.pop(key, None)
        return len(self._store)
