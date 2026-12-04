"""Window invariants over Unicode code points and identity-based linked lists."""

from __future__ import annotations

from dataclasses import dataclass


def longest_unique_substring(text: str) -> str:
    """Return the earliest longest substring with distinct Unicode code points."""
    last: dict[str, int] = {}
    left = best_start = best_length = 0
    for right, character in enumerate(text):
        left = max(left, last.get(character, -1) + 1)
        last[character] = right
        length = right - left + 1
        if length > best_length:
            best_start, best_length = left, length
    return text[best_start : best_start + best_length]


@dataclass(eq=False)
class Node:
    value: object
    next: Node | None = None


def intersection_node(first: Node | None, second: Node | None) -> Node | None:
    """Find shared node identity; inputs must be acyclic and remain unchanged."""
    left, right = first, second
    while left is not right:
        left = left.next if left is not None else second
        right = right.next if right is not None else first
    return left
