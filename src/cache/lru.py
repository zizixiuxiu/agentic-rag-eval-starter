import threading
import time
from collections.abc import Callable
from typing import Any


class _Node:
    def __init__(self, key: str = "", value: Any = None, expires_at: float | None = None) -> None:
        self.key = key
        self.value = value
        self.expires_at = expires_at
        self.prev: _Node | None = None
        self.next: _Node | None = None


class LRUCache:
    """Thread-safe O(1) LRU cache with optional TTL and hit-rate telemetry."""

    def __init__(
        self,
        capacity: int = 128,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._cache: dict[str, _Node] = {}
        self._head = _Node()
        self._tail = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head
        self.hits = 0
        self.misses = 0

    def _remove(self, node: _Node) -> None:
        prev_node = node.prev
        next_node = node.next
        if prev_node is not None:
            prev_node.next = next_node
        if next_node is not None:
            next_node.prev = prev_node

    def _add_to_head(self, node: _Node) -> None:
        first = self._head.next
        node.prev = self._head
        node.next = first
        self._head.next = node
        if first is not None:
            first.prev = node

    def _is_expired(self, node: _Node) -> bool:
        return node.expires_at is not None and self._clock() >= node.expires_at

    def get(self, key: str) -> Any | None:
        with self._lock:
            node = self._cache.get(key)
            if node is None:
                self.misses += 1
                return None
            if self._is_expired(node):
                self._remove(node)
                del self._cache[key]
                self.misses += 1
                return None
            self._remove(node)
            self._add_to_head(node)
            self.hits += 1
            return node.value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            expires_at = self._clock() + self.ttl_seconds if self.ttl_seconds is not None else None
            if key in self._cache:
                node = self._cache[key]
                node.value = value
                node.expires_at = expires_at
                self._remove(node)
                self._add_to_head(node)
                return

            node = _Node(key=key, value=value, expires_at=expires_at)
            self._cache[key] = node
            self._add_to_head(node)
            if len(self._cache) > self.capacity:
                oldest = self._tail.prev
                if oldest is not None and oldest is not self._head:
                    self._remove(oldest)
                    del self._cache[oldest.key]

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def hit_rate(self) -> float:
        with self._lock:
            total = self.hits + self.misses
            return round(self.hits / total, 4) if total > 0 else 0.0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "size": self.size,
                "capacity": self.capacity,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": self.hit_rate,
            }
