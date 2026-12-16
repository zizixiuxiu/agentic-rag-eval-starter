from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class _Flight:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None


class SingleFlight:
    """Coalesce concurrent calls for the same key so only one hits downstream DB."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[str, _Flight] = {}
        self.executions = 0
        self.coalesced = 0

    def do(self, key: str, fn: Callable[[], T]) -> tuple[T, bool]:
        with self._lock:
            existing = self._inflight.get(key)
            if existing is not None:
                self.coalesced += 1
                is_owner = False
                flight = existing
            else:
                flight = _Flight()
                self._inflight[key] = flight
                self.executions += 1
                is_owner = True

        if not is_owner:
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            return flight.value, True

        try:
            result = fn()
            flight.value = result
            return result, False
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            flight.event.set()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "executions": self.executions,
                "coalesced": self.coalesced,
                "inflight": len(self._inflight),
            }
