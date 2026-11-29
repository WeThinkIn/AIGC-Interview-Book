"""Stable top-k with bounded selection memory."""

import heapq
import math
from collections.abc import Callable, Iterable, Sized
from typing import Literal, TypeVar

T = TypeVar("T")


def stable_topk(
    items: Iterable[T],
    k: int,
    *,
    score: Callable[[T], float],
    strategy: Literal["auto", "heap", "sort"] = "auto",
) -> list[T]:
    """Highest finite scores first; equal scores retain input order.

    Score is evaluated once per consumed item. k == 0 does not consume items.
    Auto uses a heap for streams and small k; for sized inputs with k >= n/4 it
    sorts instead. This crossover is a transparent heuristic, not a universal
    optimum. Heap selection uses O(k) extra memory and O(n log k) work; sorting
    uses O(n) memory and O(n log n) work. Items need not be comparable.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if strategy not in {"auto", "heap", "sort"}:
        raise ValueError("unknown selection strategy")
    if k == 0:
        return []

    def rank(pair: tuple[int, T]) -> tuple[float, int]:
        index, item = pair
        value = float(score(item))
        if not math.isfinite(value):
            raise ValueError("score must be finite")
        return -value, index

    use_sort = strategy == "sort" or (
        strategy == "auto" and isinstance(items, Sized) and k * 4 >= len(items)
    )
    selected = (
        sorted(enumerate(items), key=rank)[:k]
        if use_sort
        else heapq.nsmallest(k, enumerate(items), key=rank)
    )
    return [item for _, item in selected]
