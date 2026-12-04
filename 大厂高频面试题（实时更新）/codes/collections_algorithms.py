"""Readable reference implementations for cache, sequence, and tree interviews.

These functions assume finite acyclic lists/trees and ordered integer arrays.
They are correctness baselines, not concurrent services or benchmark winners.
"""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass


@dataclass(slots=True)
class _Link:
    key: int | None = None
    value: int | None = None
    previous: "_Link | None" = None
    following: "_Link | None" = None


class LRUCache:
    """Integer-key/value LRU; get returns None on a miss. Not thread-safe."""

    def __init__(self, capacity: int) -> None:
        if type(capacity) is not int or capacity < 0:
            raise ValueError("capacity must be a nonnegative integer")
        self.capacity = capacity
        self._entries: dict[int, _Link] = {}
        self._root = _Link()
        self._root.previous = self._root.following = self._root

    @staticmethod
    def _detach(node: _Link) -> None:
        before, after = node.previous, node.following
        assert before is not None and after is not None
        before.following = after
        after.previous = before

    def _append_newest(self, node: _Link) -> None:
        last = self._root.previous
        assert last is not None
        node.previous, node.following = last, self._root
        last.following = node
        self._root.previous = node

    def get(self, key: int) -> int | None:
        node = self._entries.get(key)
        if node is None:
            return None
        self._detach(node)
        self._append_newest(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        if self.capacity == 0:
            return
        node = self._entries.get(key)
        if node is not None:
            node.value = value
            self._detach(node)
            self._append_newest(node)
            return
        node = _Link(key, value)
        self._entries[key] = node
        self._append_newest(node)
        if len(self._entries) > self.capacity:
            oldest = self._root.following
            assert oldest is not None and oldest.key is not None
            self._detach(oldest)
            del self._entries[oldest.key]


@dataclass(slots=True)
class ListNode:
    value: int
    next: "ListNode | None" = None


def reverse_list(head: ListNode | None) -> ListNode | None:
    """Reverse a finite, acyclic linked list in place."""
    previous = None
    while head is not None:
        following = head.next
        head.next = previous
        previous, head = head, following
    return previous


def intersect_sorted(
    left: Sequence[int], right: Sequence[int], *, unique: bool = True
) -> list[int]:
    """Intersect ascending arrays; unique=False preserves minimum multiplicities."""
    result: list[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] < right[j]:
            i += 1
        elif left[i] > right[j]:
            j += 1
        else:
            value = left[i]
            if not unique or not result or value != result[-1]:
                result.append(value)
            i += 1
            j += 1
    return result


def intersect_events(events: Iterable[tuple[str, int]]) -> Iterator[int]:
    """Yield each value once when both unordered streams have emitted it.

    Memory is O(number of distinct historical values), and is deliberately not
    claimed bounded. Production recovery must coordinate state and output.
    """
    seen: dict[int, int] = {}
    for side, value in events:
        if side not in {"A", "B"}:
            raise ValueError("side must be A or B")
        before = seen.get(value, 0)
        after = before | (1 if side == "A" else 2)
        seen[value] = after
        if before != 3 and after == 3:
            yield value


@dataclass(slots=True)
class TreeNode:
    value: int
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None


def is_substructure(tree: TreeNode | None, pattern: TreeNode | None) -> bool:
    """An empty pattern is not a substructure; tree may have extra descendants."""
    if tree is None or pattern is None:
        return False

    def matches(start: TreeNode) -> bool:
        pairs: list[tuple[TreeNode | None, TreeNode | None]] = [(start, pattern)]
        while pairs:
            actual, expected = pairs.pop()
            if expected is None:
                continue
            if actual is None or actual.value != expected.value:
                return False
            pairs.append((actual.left, expected.left))
            pairs.append((actual.right, expected.right))
        return True

    candidates = [tree]
    while candidates:
        node = candidates.pop()
        if matches(node):
            return True
        if node.right is not None:
            candidates.append(node.right)
        if node.left is not None:
            candidates.append(node.left)
    return False


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge closed intervals, including touching endpoints, without input edits."""
    ordered = sorted(intervals)
    if any(start > end for start, end in ordered):
        raise ValueError("interval start must not exceed end")
    result: list[tuple[int, int]] = []
    for start, end in ordered:
        if result and start <= result[-1][1]:
            previous_start, previous_end = result[-1]
            result[-1] = (previous_start, max(previous_end, end))
        else:
            result.append((start, end))
    return result
