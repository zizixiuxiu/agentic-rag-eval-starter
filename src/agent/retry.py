from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class NonRetryableError(Exception):
    """Raised when an error should fail fast without retrying."""


class RetryExhaustedError(RuntimeError):
    """Raised when all retry attempts have been exhausted."""

    def __init__(self, attempts: int, last_error: Exception) -> None:
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(f"Failed after {attempts} attempts: {last_error}")


@dataclass(frozen=True)
class RetryResult(Generic[T]):
    value: T
    attempts: int
    delays: list[float] = field(default_factory=list)
    dedup_hit: bool = False


def run_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.05,
    max_delay: float = 0.5,
    idempotency_key: str | None = None,
    dedup_store: dict[str, Any] | None = None,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> RetryResult[T]:
    """Execute fn with exponential backoff, full jitter, and idempotency dedup."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    if idempotency_key is not None and dedup_store is not None and idempotency_key in dedup_store:
        return RetryResult(
            value=dedup_store[idempotency_key],
            attempts=0,
            delays=[],
            dedup_hit=True,
        )

    delays: list[float] = []
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = fn()
            if idempotency_key is not None and dedup_store is not None:
                dedup_store[idempotency_key] = result
            return RetryResult(value=result, attempts=attempt, delays=delays, dedup_hit=False)
        except NonRetryableError:
            raise
        except retryable_exceptions as exc:
            last_error = exc
            if attempt >= max_attempts:
                break
            cap = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay = round(max(0.0, jitter_fn(0.0, cap)), 6)
            delays.append(delay)
            if delay > 0:
                sleep_fn(delay)

    assert last_error is not None
    raise RetryExhaustedError(attempts=max_attempts, last_error=last_error) from last_error
