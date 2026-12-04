"""Reference array algorithms with explicit empty-input and tie contracts."""

from collections import deque
from collections.abc import Iterable, Sequence
from heapq import nsmallest


def two_sum(values: Sequence[int], target: int) -> tuple[int, int] | None:
    """Return the first discovered pair of distinct indices, or None."""
    seen: dict[int, int] = {}
    for index, value in enumerate(values):
        complement = target - value
        if complement in seen:
            return seen[complement], index
        seen.setdefault(value, index)
    return None


def max_product_subarray(values: Sequence[int]) -> int:
    """Exact nonempty contiguous product; constant count of integer states."""
    if not values:
        raise ValueError("values must be nonempty")
    high = low = best = values[0]
    for index in range(1, len(values)):
        value = values[index]
        from_high, from_low = value * high, value * low
        high = max(value, from_high, from_low)
        low = min(value, from_high, from_low)
        best = max(best, high)
    return best


def sliding_window_max(values: Sequence[int], width: int) -> list[int]:
    """Return the maximum in every full window; reject an invalid window."""
    if type(width) is not int or not 1 <= width <= len(values):
        raise ValueError("width must be an integer from 1 to len(values)")
    candidates: deque[int] = deque()
    result = []
    for index, value in enumerate(values):
        while candidates and candidates[0] <= index - width:
            candidates.popleft()
        while candidates and values[candidates[-1]] <= value:
            candidates.pop()
        candidates.append(index)
        if index >= width - 1:
            result.append(values[candidates[0]])
    return result


def count_subarrays_sum_k(values: Iterable[int], target: int) -> int:
    """Count distinct nonempty intervals, allowing negative elements."""
    frequencies = {0: 1}
    prefix = count = 0
    for value in values:
        prefix += value
        count += frequencies.get(prefix - target, 0)
        frequencies[prefix] = frequencies.get(prefix, 0) + 1
    return count


def lowest_valid_prices(
    records: Iterable[tuple[int, int, int]], limit: int = 4
) -> list[tuple[int, int, int]]:
    """Filter nonzero sold/buy flags, then order by price and original index."""
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    valid = ((index, row) for index, row in enumerate(records) if row[1] != 0 and row[2] != 0)
    chosen = nsmallest(limit, valid, key=lambda item: (item[1][0], item[0]))
    return [row for _, row in chosen]
