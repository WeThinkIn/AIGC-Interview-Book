"""Deadline-bounded retries for explicitly safe-to-repeat operations."""

import asyncio
import math
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


class TransientError(Exception):
    """Adapter-classified retryable failure; unknown outcomes need reconciliation."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    attempts: int = 3
    total_timeout: float = 10.0
    base_delay: float = 0.1
    max_delay: float = 2.0

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("attempts must be positive")
        if not all(
            math.isfinite(x) for x in (self.total_timeout, self.base_delay, self.max_delay)
        ):
            raise ValueError("policy values must be finite")
        if self.total_timeout <= 0 or not 0 <= self.base_delay <= self.max_delay:
            raise ValueError("invalid timeout or delay bounds")


async def retry_async(
    call: Callable[[], Awaitable[T]],
    *,
    idempotent: bool,
    policy: RetryPolicy = RetryPolicy(),
    limiter: asyncio.Semaphore | None = None,
    random_fraction: Callable[[], float] = random.random,
) -> T:
    """Retry only TransientError; cancellation and other errors propagate.

    The absolute deadline covers admission, attempts and backoff. The semaphore
    bounds in-flight calls, not requests per second. Backoff holds no permit.
    Cancellation cannot undo remote work or forcibly stop a non-cooperative task.
    """
    if policy.attempts > 1 and not idempotent:
        raise ValueError("automatic retries require an idempotent operation")
    deadline = asyncio.get_running_loop().time() + policy.total_timeout
    delay = policy.base_delay
    async with asyncio.timeout_at(deadline):
        for attempt in range(policy.attempts):
            try:
                if limiter is None:
                    return await call()
                async with limiter:
                    return await call()
            except TransientError:
                if attempt + 1 == policy.attempts:
                    raise
            fraction = random_fraction()
            if not 0 <= fraction <= 1:
                raise ValueError("random_fraction must be within [0, 1]")
            await asyncio.sleep(delay * fraction)
            delay = min(delay * 2, policy.max_delay)
    raise AssertionError("unreachable")
