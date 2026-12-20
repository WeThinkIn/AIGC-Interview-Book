"""Independently verify the three free CN questions without an exampleTestcases stream."""

import heapq
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

from local_batch import Batch

BATCH = Batch("fallback")


def check(t, n, fn, args, expected, public):
    if n == "LCR 158":
        want = Counter(args[0]).most_common(1)[0][0]
    elif n == "LCR 107":
        matrix = args[0]
        zeros = [
            (r, c) for r, row in enumerate(matrix) for c, v in enumerate(row) if not v
        ]
        want = [
            [min(abs(r - i) + abs(c - j) for i, j in zeros) for c in range(len(row))]
            for r, row in enumerate(matrix)
        ]
    else:
        grid, start, end = args
        todo = [(0, *start)]
        seen = set()
        while todo:
            cost, r, c = heapq.heappop(todo)
            if [r, c] == end:
                want = cost
                break
            if (r, c) in seen:
                continue
            seen.add((r, c))
            for direction, (i, j) in zip(
                "><^v", [(r, c + 1), (r, c - 1), (r - 1, c), (r + 1, c)]
            ):
                if 0 <= i < len(grid) and 0 <= j < len(grid[0]):
                    heapq.heappush(todo, (cost + (grid[r][c] != direction), i, j))
    if public:
        t.assertEqual(want, expected)
    t.assertEqual(fn(*args), want)


def generate(n):
    rng = random.Random(n)
    for _ in range(150):
        h, w = rng.randint(1, 8), rng.randint(1, 8)
        if n == "LCR 158":
            stock = [rng.randint(1, 20)] * (h * w) + rng.choices(range(10), k=h * w - 1)
            rng.shuffle(stock)
            yield [stock]
        elif n == "LCR 107":
            grid = [rng.choices([0, 1], k=w) for i in range(h)]
            grid[rng.randrange(h)][rng.randrange(w)] = 0
            yield [grid]
        else:

            def cell():
                return [rng.randrange(h), rng.randrange(w)]

            yield [
                ["".join(rng.choices("^v<>", k=w)) for i in range(h)],
                cell(),
                cell(),
            ]


class FallbackTests(unittest.TestCase):
    pass


required = {"LCR 158", "LCR 107", "LCP 56"}
for key in required:
    setattr(
        FallbackTests,
        "test_" + key.replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )

if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
