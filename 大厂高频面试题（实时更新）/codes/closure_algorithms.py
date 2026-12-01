"""Reference algorithms with explicit input and tie contracts."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Hashable, Mapping, Sequence
from heapq import nsmallest
from pathlib import Path
from typing import TextIO

from tree_algorithms import TreeNode


def maximum_subarray(values: Sequence[int]) -> tuple[int, int, int]:
    """Return inclusive (left, right, total); earliest right, then left on ties."""
    if len(values) == 0:
        raise ValueError("a nonempty sequence is required")
    current = best = values[0]
    start = left = right = 0
    for index in range(1, len(values)):
        value = values[index]
        if current < 0:
            current, start = value, index
        else:
            current += value
        if current > best:
            best, left, right = current, start, index
    return left, right, best


def three_sum_closest(values: Sequence[int], target: int = 0):
    """Return (sum, sorted triple); equal distances prefer the smaller sum."""
    if len(values) < 3:
        raise ValueError("at least three elements are required")
    ordered = sorted(values)
    triple = tuple(ordered[:3])
    best = sum(triple)
    for index in range(len(ordered) - 2):
        left, right = index + 1, len(ordered) - 1
        while left < right:
            current = ordered[index] + ordered[left] + ordered[right]
            if (abs(current - target), current) < (abs(best - target), best):
                best = current
                triple = (ordered[index], ordered[left], ordered[right])
            if current == target:
                return current, (ordered[index], ordered[left], ordered[right])
            if current < target:
                left += 1
            else:
                right -= 1
    return best, triple


def product_except_self(values: Sequence[int]) -> list[int]:
    result = [1] * len(values)
    prefix = 1
    for index, value in enumerate(values):
        result[index] = prefix
        prefix *= value
    suffix = 1
    for index in range(len(values) - 1, -1, -1):
        result[index] *= suffix
        suffix *= values[index]
    return result


def reconstruct_tree(preorder: Sequence[int], inorder: Sequence[int]):
    """Build a unique-key tree iteratively; reject inconsistent traversals."""
    size = len(preorder)
    if len(inorder) != size:
        raise ValueError("lengths differ")
    if len(set(preorder)) != size or set(preorder) != set(inorder):
        raise ValueError("traversals require the same unique keys")
    if not size:
        return None
    root = TreeNode(preorder[0])
    stack = [root]
    position = 0
    for index in range(1, size):
        node = TreeNode(preorder[index])
        if position >= size:
            raise ValueError("inconsistent traversals")
        if stack[-1].key != inorder[position]:
            stack[-1].left = node
        else:
            parent = None
            while stack and position < size and stack[-1].key == inorder[position]:
                parent = stack.pop()
                position += 1
            assert parent is not None
            parent.right = node
        stack.append(node)
    while stack and position < size and stack[-1].key == inorder[position]:
        stack.pop()
        position += 1
    if stack or position != size:
        raise ValueError("inconsistent traversals")
    return root


WIN_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)


def tic_tac_toe_status(rows: Sequence[str]) -> str:
    """Standard 3x3 game: X first, alternating turns, stop at first win."""
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        raise ValueError("expected three rows of three characters")
    cells = "".join(rows)
    if set(cells) - set("XO."):
        raise ValueError("only X, O, and . are permitted")
    nx, no = cells.count("X"), cells.count("O")
    if nx not in (no, no + 1):
        raise ValueError("invalid turn counts")
    winners = {
        cells[a]
        for a, b, c in WIN_LINES
        if cells[a] != "." and cells[a] == cells[b] == cells[c]
    }
    if len(winners) > 1:
        raise ValueError("both players cannot win")
    if "X" in winners:
        if nx != no + 1:
            raise ValueError("invalid counts after X win")
        return "X wins"
    if "O" in winners:
        if nx != no:
            raise ValueError("invalid counts after O win")
        return "O wins"
    if "." not in cells:
        return "draw"
    return "X to move" if nx == no else "O to move"


def read_tic_tac_toe(path: str | Path) -> str:
    return tic_tac_toe_status(Path(path).read_text(encoding="utf-8").splitlines())


def top_ngrams(handle: TextIO, width: int, k: int, block_size: int = 65536):
    """Exact, overlapping Unicode-codepoint grams; preserve whitespace."""
    for name, value in (("width", width), ("k", k), ("block_size", block_size)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if width <= 0 or block_size <= 0 or k < 0:
        raise ValueError("positive width/block_size and nonnegative k required")
    if k == 0:
        return []
    counts: Counter[str] = Counter()
    carry = ""
    while chunk := handle.read(block_size):
        text = carry + chunk
        counts.update(text[index:index + width] for index in range(len(text) - width + 1))
        carry = text[-(width - 1):] if width > 1 else ""
    return nsmallest(k, counts.items(), key=lambda pair: (-pair[1], pair[0]))


def traverse(
    graph: Mapping[Hashable, Sequence[Hashable]], start: Hashable, *, breadth: bool = True
) -> list[Hashable]:
    """Reachable vertices only; missing adjacency entries denote leaves."""
    pending = deque([start])
    seen = {start}
    order = []
    while pending:
        node = pending.popleft() if breadth else pending.pop()
        order.append(node)
        neighbors = graph.get(node, ())
        for neighbor in neighbors if breadth else reversed(neighbors):
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    return order


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate a 3x3 X/O/. text board")
    parser.add_argument("board", type=Path)
    print(read_tic_tac_toe(parser.parse_args().board))
