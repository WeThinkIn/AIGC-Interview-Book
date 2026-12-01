"""Exact interview references with explicit ordering and interval contracts."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from heapq import heappush, heapreplace
from typing import Any


def stack_output_possible(source: str, target: str) -> bool:
    """Decide stack realizability, including ambiguous duplicate characters.

    Unique input symbols use a linear greedy scan. Duplicates use interval
    dynamic programming: O(n**4) time and O(n**3) memo entries in the worst
    case, plus recursion depth O(n). The duplicate branch is a small-input
    correctness reference, not a large-input production parser.
    """
    counts = Counter(source)
    if counts != Counter(target):
        return False
    if source == target:
        return True
    if len(counts) == len(source):
        stack = []
        output = 0
        for value in source:
            stack.append(value)
            while stack and output < len(target) and stack[-1] == target[output]:
                stack.pop()
                output += 1
        return output == len(target)

    @cache
    def possible(start: int, wanted: int, length: int) -> bool:
        if length == 0:
            return True
        # The first input stays below the next k inputs until they are popped.
        for k in range(length):
            if target[wanted + k] != source[start]:
                continue
            if possible(start + 1, wanted, k) and possible(
                start + k + 1, wanted + k + 1, length - k - 1
            ):
                return True
        return False

    return possible(0, 0, len(source))


def judge_structure(source: str, target: str) -> str:
    if source == target:
        return "both"
    return "stack" if stack_output_possible(source, target) else "neither"


def count_xor_triangles(n: int) -> int:
    """Count 1 <= a <= b <= c <= n, xor zero, strict triangle inequality."""
    if type(n) is not int or n < 0:
        raise ValueError("n must be a nonnegative integer")
    total = 0
    for a in range(1, n + 1):
        for b in range(a, n + 1):
            c = a ^ b
            if b <= c <= n and (a & b) != 0:
                total += 1
    return total


def max_task_value(tasks: Iterable[tuple[int, int, int]]) -> int:
    """Weighted scheduling of positive-duration half-open intervals.

    Empty schedules are allowed. Zero-duration jobs are rejected because
    their resource and ordering semantics require a different contract.
    """
    ordered = list(tasks)
    if any(start >= end for start, end, _ in ordered):
        raise ValueError("each task must have start < end")
    ordered.sort(key=lambda task: task[1])
    ends = [end for _, end, _ in ordered]
    best = [0] * (len(ordered) + 1)
    for i, (start, _, value) in enumerate(ordered, 1):
        compatible = bisect_right(ends, start, 0, i - 1)
        best[i] = max(best[i - 1], best[compatible] + value)
    return best[-1]


def longest_increasing_edge_chain(edges: Sequence[tuple[int, int, int]]) -> int:
    """Respect input order and strictly increasing weights; vertices may repeat."""
    weights: dict[int, list[int]] = defaultdict(list)
    for _, end, weight in edges:
        weights[end].append(weight)
    coordinates = {vertex: sorted(set(values)) for vertex, values in weights.items()}
    trees = {vertex: [0] * (len(values) + 1) for vertex, values in coordinates.items()}
    answer = 0
    for start, end, weight in edges:
        previous = 0
        if start in coordinates:
            rank = bisect_left(coordinates[start], weight)
            tree = trees[start]
            while rank:
                previous = max(previous, tree[rank])
                rank -= rank & -rank
        current = previous + 1
        rank = bisect_left(coordinates[end], weight) + 1
        tree = trees[end]
        while rank < len(tree):
            tree[rank] = max(tree[rank], current)
            rank += rank & -rank
        answer = max(answer, current)
    return answer


def min_conveyor_reversals(requirements: Sequence[int], direction: int = 1) -> int | None:
    """Keys are a reusable threshold; opening adds one and consumes none.

    Boxes that cannot open pass by without blocking. Start at the first end
    in the given direction; every reversal changes travel direction.
    """
    if direction not in (-1, 1) or isinstance(direction, bool):
        raise ValueError("direction must be -1 or 1")
    if any(type(value) is not int or value < 0 for value in requirements):
        raise ValueError("requirements must be nonnegative integers")
    opened = bytearray(len(requirements))
    keys = turns = 0
    while keys < len(requirements):
        before = keys
        indices = (
            range(len(requirements)) if direction == 1 else range(len(requirements) - 1, -1, -1)
        )
        for index in indices:
            if not opened[index] and requirements[index] <= keys:
                opened[index] = 1
                keys += 1
        if keys == len(requirements):
            return turns
        if keys == before:
            return None
        direction = -direction
        turns += 1
    return turns


def top_k_largest(values: Iterable[int], k: int) -> list[int]:
    """Retain duplicate values; return at most k values in descending order."""
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if k == 0:
        return []
    heap: list[int] = []
    for value in values:
        if len(heap) < k:
            heappush(heap, value)
        elif value > heap[0]:
            heapreplace(heap, value)
    return sorted(heap, reverse=True)


def build_forest(
    items: Iterable[Mapping[str, Any]], *, orphan_as_root: bool = False
) -> list[dict]:
    """Build a forest in input order, rejecting duplicate IDs and parent cycles.

    IDs are strings or integers (not bool or None). None means no parent.
    Nodes are shallow copies: input mappings are not modified, but nested
    payload objects other than children remain shared with the caller.
    """
    nodes = {}
    for item in items:
        identity = item["id"]
        parent = item.get("parent_id")
        if type(identity) not in (str, int) or (
            parent is not None and type(parent) not in (str, int)
        ):
            raise ValueError("IDs must be strings or integers; only parent may be None")
        if identity in nodes:
            raise ValueError(f"duplicate id: {identity!r}")
        nodes[identity] = {**item, "children": []}
    parents = {}
    for identity, node in nodes.items():
        parent = node.get("parent_id")
        if parent is not None and parent not in nodes:
            if not orphan_as_root:
                raise ValueError(f"missing parent for {identity!r}")
            parent = None
        parents[identity] = parent
    finished = set()
    for identity in nodes:
        path = set()
        current = identity
        while current is not None and current not in finished:
            if current in path:
                raise ValueError("parent cycle")
            path.add(current)
            current = parents[current]
        finished.update(path)
    roots = []
    for identity, node in nodes.items():
        parent = parents[identity]
        if parent is None:
            roots.append(node)
        else:
            nodes[parent]["children"].append(node)
    return roots


def zigzag_level_order(root) -> list[list[Any]]:
    """Input is a finite tree with value/left/right attributes."""
    if root is None:
        return []
    queue = deque([root])
    result = []
    while queue:
        level = []
        for _ in range(len(queue)):
            node = queue.popleft()
            level.append(node.value)
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
        if len(result) % 2:
            level.reverse()
        result.append(level)
    return result
