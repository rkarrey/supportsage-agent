"""Small in-memory TTL cache with an injectable clock."""

from __future__ import annotations

import time
from typing import Any, Callable


def normalize_query(q: str) -> str:
    """Lowercase, trim and collapse whitespace so equivalent queries share a cache key."""
    return " ".join(q.lower().split())


class TTLCache:
    def __init__(self, ttl_s: float, clock: Callable[[], float] = time.monotonic):
        self.ttl_s = ttl_s
        self._clock = clock
        self._items: dict[Any, tuple[float, Any]] = {}

    def get(self, key: Any) -> Any | None:
        entry = self._items.get(key)
        if entry is None:
            return None
        stored_at, value = entry
        if self._clock() - stored_at >= self.ttl_s:
            del self._items[key]
            return None
        return value

    def set(self, key: Any, value: Any) -> None:
        self._items[key] = (self._clock(), value)
