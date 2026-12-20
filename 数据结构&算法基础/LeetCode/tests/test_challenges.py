"""Cross-check ordinary and constructive problems on the CN challenge track."""

import sys
import unittest
from collections import deque
from functools import cache
from itertools import combinations
from pathlib import Path
import random

from local_batch import Batch
from test_hot100 import TreeNode, tree, nodes
from test_core import serialize

BATCH = Batch("challenges", dict(TreeNode=TreeNode))


def spread(t, n, starts):
    green = {tuple(p) for p in starts}
    t.assertEqual(len(green), len(starts))
    # Edge-count lower bound valid for every legal plan.
    t.assertEqual(len(green), (n * (n + 3) + 3) // 4)
    t.assertTrue(all(1 <= i <= n and 1 <= j < 2 * i for i, j in green))
    todo = deque(green)
    count = {}
    while todo:
        i, j = todo.popleft()
        across = (i + 1, j + 1) if j % 2 else (i - 1, j - 1)
        for p in ((i, j - 1), (i, j + 1), across):
            a, b = p
            if p in green or not (1 <= a <= n and 1 <= b < 2 * a):
                continue
            count[p] = count.get(p, 0) + 1
            if count[p] == 2:
                green.add(p)
                todo.append(p)
    t.assertEqual(len(green), n * n)


def schedule(root):
    order = nodes(root)
    children = [[order.index(x) for x in [v.left, v.right] if x] for v in order]

    @cache
    def go(times):
        ready = [
            i
            for i, left in enumerate(times)
            if left and all(not times[c] for c in children[i])
        ]
        if not ready:
            return 0
        best = sum(times)
        for use in combinations(ready, min(2, len(ready))):
            left = list(times)
            for i in use:
                left[i] -= 1
            best = min(best, 1 + go(tuple(left)))
        return best

    result = go(tuple(2 * v.val for v in order)) / 2
    go.cache_clear()
    return result


def tennis(limit, board):
    h, w = len(board), len(board[0])
    points = []
    for i in range(h):
        for j in range(w):
            if board[i][j] != "." or int(i in (0, h - 1)) + int(j in (0, w - 1)) != 1:
                continue
            x, y = i, j
            a, b = ((i == 0) - (i == h - 1)), ((j == 0) - (j == w - 1))
            for _ in range(limit):
                x, y = x + a, y + b
                if not (0 <= x < h and 0 <= y < w):
                    break
                ch = board[x][y]
                if ch == "O":
                    points.append([i, j])
                    break
                if ch == "E":
                    a, b = b, -a
                elif ch == "W":
                    a, b = -b, a
    return points


def check(t, n, fn, args, expected, public):
    k = int(n[-2:])
    if k == 8:
        changes, queries = args
        levels = [[0, 0, 0]]
        for row in changes:
            levels.append([a + b for a, b in zip(levels[-1], row)])
        want = [
            next(
                (i for i, l in enumerate(levels) if all(a >= b for a, b in zip(l, q))),
                -1,
            )
            for q in queries
        ]
    if k == 10:
        args = [tree(args[0])]
        want = schedule(*args)
    if k == 12:
        arr, m = args
        n = len(arr)

        def cost(cuts):
            sections = [arr[i:j] for i, j in zip((0,) + cuts, cuts + (n,))]
            return max(sum(v) - max(v) for v in sections)

        want = min(cost(cuts) for cuts in combinations(range(1, n), min(m, n) - 1))
    if k == 40:
        nums, cnt = args
        want = max(
            (sum(x) for x in combinations(nums, cnt) if sum(x) % 2 == 0), default=0
        )
    if k == 52:
        args = [tree(args[0]), args[1]]
        red = set()
        for color, low, high in args[1]:
            for node in nodes(args[0]):
                if low <= node.val <= high:
                    if color:
                        red.add(node)
                    else:
                        red.discard(node)
        want = len(red)
    if k == 63:
        t.assertCountEqual(fn(*args), tennis(*args))
        return
    if k == 70:
        spread(t, args[0], fn(*args))
        if public:
            spread(t, args[0], expected)
        return
    if expected is not None:
        t.assertEqual(want, expected)
    t.assertEqual(fn(*args), want)


def generate(n):
    k = int(n[-2:])
    rng = random.Random(n)
    ri = rng.randint
    if k == 70:
        for length in range(1, 101):
            yield [length]
        return
    for _ in range(150):
        if k == 8:
            yield [
                [[ri(0, 4) for _ in range(3)] for _ in range(ri(1, 15))],
                [[ri(0, 20) for _ in range(3)] for _ in range(ri(1, 12))],
            ]
        if k == 10:
            yield [[ri(1, 2) for _ in range(ri(1, 7))]]
        if k == 12:
            yield [[ri(1, 20) for _ in range(ri(1, 11))], ri(1, 11)]
        if k == 40:
            size = ri(1, 13)
            yield [[ri(1, 1000) for i in range(size)], ri(1, size)]
        if k == 52:
            values = sorted(rng.sample(range(100), ri(1, 35)))

            def bst(vs):
                if not vs:
                    return None
                j = rng.randrange(len(vs))
                return TreeNode(vs[j], bst(vs[:j]), bst(vs[j + 1 :]))

            yield [
                serialize(bst(values)),
                [
                    [ri(0, 1), *sorted(rng.choices(values, k=2))]
                    for i in range(ri(1, 20))
                ],
            ]
        if k == 63:
            h, w = ri(1, 10), ri(1, 10)
            yield [ri(1, 36), ["".join(rng.choices("...WEO", k=w)) for i in range(h)]]


class ChallengeTests(unittest.TestCase):
    pass


required = {f"LCP {i:02}" for i in (8, 10, 12, 40, 52, 63, 70)}
for key in sorted(required):
    setattr(
        ChallengeTests,
        "test_" + key.replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )


if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
