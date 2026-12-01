"""Exact per-process admission window using a monotonic clock."""
from collections import deque
from collections.abc import Callable
from threading import Lock
from time import monotonic_ns


class SlidingWindow:
    def __init__(self, limit: int, window_ns: int, *, clock: Callable[[], int] = monotonic_ns):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if isinstance(window_ns, bool) or not isinstance(window_ns, int) or window_ns <= 0:
            raise ValueError("window_ns must be a positive integer")
        self._limit = limit
        self._window = window_ns
        self._clock = clock
        self._times: deque[int] = deque()
        self._lock = Lock()

    def allow(self) -> bool:
        with self._lock:
            now = self._clock()  # Read after acquiring the lock to preserve order.
            cutoff = now - self._window
            while self._times and self._times[0] <= cutoff:
                self._times.popleft()
            if len(self._times) >= self._limit:
                return False
            self._times.append(now)
            return True
