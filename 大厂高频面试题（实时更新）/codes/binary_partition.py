"""Exact median of sorted integer sequences; inputs must support O(1) indexing."""

from collections.abc import Sequence
from fractions import Fraction


def median_sorted_arrays(a: Sequence[int], b: Sequence[int]) -> int | Fraction:
    """Find the median without copying. Sortedness is a caller precondition."""
    if len(a) > len(b):
        a, b = b, a
    m, n = len(a), len(b)
    if m + n == 0:
        raise ValueError("the median of two empty arrays is undefined")
    half = (m + n + 1) // 2
    low, high = 0, m
    while low <= high:
        i = (low + high) // 2
        j = half - i
        if i > 0 and j < n and a[i - 1] > b[j]:
            high = i - 1
            continue
        if j > 0 and i < m and b[j - 1] > a[i]:
            low = i + 1
            continue

        if i == 0:
            left_max = b[j - 1]
        elif j == 0:
            left_max = a[i - 1]
        else:
            left_max = max(a[i - 1], b[j - 1])
        if (m + n) % 2:
            return left_max

        if i == m:
            right_min = b[j]
        elif j == n:
            right_min = a[i]
        else:
            right_min = min(a[i], b[j])
        return Fraction(left_max + right_min, 2)
    raise ValueError("no valid partition; inputs violate the sortedness contract")
