"""Reference interview algorithms with explicit mutation and tie contracts.

Integer sequences and finite acyclic lists are assumed where annotated. These
implementations prioritize auditable invariants, not a universal speed claim.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from heapq import nsmallest
from math import fsum, isfinite
from typing import Any

from collections_algorithms import ListNode


def quicksort(values: list[int]) -> None:
    """Sort in place with three-way partitions and O(log n) pending ranges.

    Middle-position pivots are deterministic: typical time is O(n log n), but
    adversarial inputs can take O(n**2). The sort is not stable.
    """
    pending: list[tuple[int, int]] = []
    left, right = 0, len(values) - 1
    while True:
        while left < right:
            pivot = values[(left + right) // 2]
            lower = cursor = left
            upper = right
            while cursor <= upper:
                if values[cursor] < pivot:
                    values[lower], values[cursor] = values[cursor], values[lower]
                    lower += 1
                    cursor += 1
                elif values[cursor] > pivot:
                    values[cursor], values[upper] = values[upper], values[cursor]
                    upper -= 1
                else:
                    cursor += 1
            # Process the smaller partition first, deferring only the larger.
            if lower - left < right - upper:
                if upper + 1 < right:
                    pending.append((upper + 1, right))
                right = lower - 1
            else:
                if left < lower - 1:
                    pending.append((left, lower - 1))
                left = upper + 1
        if not pending:
            return
        left, right = pending.pop()


def merge_sorted_arrays(first: list[int], count: int, second: Sequence[int]) -> None:
    """Merge ascending first[:count] and second into preallocated first.

    Requires len(first) == count + len(second); sortedness is a precondition.
    Rejects direct aliasing. ``second`` must not indirectly view first's storage.
    """
    if type(count) is not int or not 0 <= count <= len(first):
        raise ValueError("count must identify a valid prefix")
    if first is second:
        raise ValueError("input arrays must not alias")
    if len(first) != count + len(second):
        raise ValueError("first must have exactly enough reserved slots")
    i, j, write = count - 1, len(second) - 1, len(first) - 1
    while j >= 0:
        if i >= 0 and first[i] > second[j]:
            first[write] = first[i]
            i -= 1
        else:
            first[write] = second[j]
            j -= 1
        write -= 1


def swap_pairs(head: ListNode | None) -> ListNode | None:
    """Swap neighboring node identities of a finite acyclic list in place."""
    sentinel = ListNode(0, head)
    previous = sentinel
    while previous.next is not None and previous.next.next is not None:
        first = previous.next
        second = first.next
        following = second.next
        first.next = following
        second.next = first
        previous.next = second
        previous = first
    return sentinel.next


def three_sum(values: Sequence[int]) -> list[tuple[int, int, int]]:
    """Return distinct sorted value triples summing to zero; preserve input."""
    ordered = sorted(values)
    result: list[tuple[int, int, int]] = []
    for fixed in range(len(ordered) - 2):
        if fixed and ordered[fixed] == ordered[fixed - 1]:
            continue
        if ordered[fixed] > 0:
            break
        left, right = fixed + 1, len(ordered) - 1
        while left < right:
            total = ordered[fixed] + ordered[left] + ordered[right]
            if total < 0:
                left += 1
            elif total > 0:
                right -= 1
            else:
                result.append((ordered[fixed], ordered[left], ordered[right]))
                left += 1
                right -= 1
                while left < right and ordered[left] == ordered[left - 1]:
                    left += 1
                while left < right and ordered[right] == ordered[right + 1]:
                    right -= 1
    return result


def min_window(source: str, target: str) -> str:
    """Shortest substring covering target's codepoint multiplicities.

    Ties favor the earliest start. Empty target or no solution returns "".
    Python Unicode codepoints are used, not grapheme clusters.
    """
    if not target or len(target) > len(source):
        return ""
    need = Counter(target)
    have: dict[str, int] = {}
    formed = left = 0
    best_start, best_length = 0, len(source) + 1
    for right, char in enumerate(source):
        if char in need:
            have[char] = have.get(char, 0) + 1
            if have[char] == need[char]:
                formed += 1
        while formed == len(need):
            length = right - left + 1
            if length < best_length:
                best_start, best_length = left, length
            outgoing = source[left]
            if outgoing in need:
                if have[outgoing] == need[outgoing]:
                    formed -= 1
                have[outgoing] -= 1
            left += 1
    return "" if best_length > len(source) else source[best_start:best_start + best_length]


def count_islands(grid: Sequence[Sequence[str]]) -> int:
    """Count four-connected '1' components without modifying a rectangular grid."""
    if not grid:
        return 0
    height, width = len(grid), len(grid[0])
    if any(len(row) != width or any(cell not in ("0", "1") for cell in row)
           for row in grid):
        raise ValueError("grid must be rectangular and contain only '0' and '1'")
    seen: set[tuple[int, int]] = set()
    count = 0
    for row in range(height):
        for col in range(width):
            if grid[row][col] != "1" or (row, col) in seen:
                continue
            count += 1
            seen.add((row, col))
            pending = [(row, col)]
            while pending:
                r, c = pending.pop()
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if (0 <= nr < height and 0 <= nc < width
                            and grid[nr][nc] == "1" and (nr, nc) not in seen):
                        seen.add((nr, nc))
                        pending.append((nr, nc))
    return count


def _nonnegative_finite(value: Any) -> float:
    if type(value) not in (int, float):
        raise ValueError("weights and counts must be built-in int or float values")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("value cannot be represented as a finite float") from exc
    if not isfinite(result) or result < 0:
        raise ValueError("weights and counts must be finite and nonnegative")
    return result


def top_notes(
    records: Iterable[Mapping[str, Any]], n: int, weights: Mapping[str, int | float]
) -> list[Mapping[str, Any]]:
    """Keep each ID's best snapshot, then return n by descending float score.

    Score ties retain original input order. Missing count fields are zero.
    Snapshots are not added together. Returned mappings are the original objects.
    n == 0 returns immediately without consuming or validating records/weights.
    """
    if type(n) is not int or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if n == 0:
        return []
    if not weights or any(not isinstance(key, str) or not key or key == "note_id"
                          for key in weights):
        raise ValueError("weights must name nonempty numeric fields other than note_id")
    factors = [(key, _nonnegative_finite(weight)) for key, weight in weights.items()]
    best: dict[str, tuple[float, int, Mapping[str, Any]]] = {}
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError("each record must be a mapping")
        note_id = record.get("note_id")
        if not isinstance(note_id, str) or not note_id:
            raise ValueError("note_id must be a nonempty string")
        try:
            score = fsum(factor * _nonnegative_finite(record.get(key, 0))
                         for key, factor in factors)
        except OverflowError as exc:
            raise ValueError("score overflow") from exc
        if not isfinite(score):
            raise ValueError("score must be finite")
        current = best.get(note_id)
        if current is None or score > current[0]:
            best[note_id] = (score, position, record)
    selected = nsmallest(n, best.values(), key=lambda item: (-item[0], item[1]))
    return [record for _, _, record in selected]
