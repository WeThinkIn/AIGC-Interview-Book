"""Check traversal invariants, all shortest routes, decimals and independent grid components."""

import sys, random, unittest, math, re
from copy import deepcopy
from fractions import Fraction
from collections import defaultdict, Counter, deque
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode, linked, ListNode, collect
from test_core import serialize
from test_lcr_a import random_bst

BATCH = Batch("second", dict(TreeNode=TreeNode, ListNode=ListNode))


def post(root):
    if not root:
        return []
    return post(root.left) + post(root.right) + [root.val]


def shortest(s, end, words):
    if end not in words:
        return []

    def adjacent(x, y):
        return sum(i != j for i, j in zip(x, y)) == 1

    # Work backwards from the target using pairwise Hamming distance.
    all_words = sorted(set(words + [s]))
    edges = {x: [y for y in all_words if adjacent(x, y)] for x in all_words}
    distance = {end: 0}
    todo = deque([end])
    while todo:
        x = todo.popleft()
        for y in edges[x]:
            if y not in distance:
                distance[y] = distance[x] + 1
                todo.append(y)
    if s not in distance:
        return []

    def build(x):
        if x == end:
            return [[x]]
        return [
            [x] + tail
            for y in edges[x]
            if distance[y] == distance[x] - 1
            for tail in build(y)
        ]

    return sorted(build(s))


def grid_components(a):
    groups = {}
    for i, row in enumerate(a):
        for j, c in enumerate(row):
            if c in "0X":
                continue
            p = (i, j)
            groups[p] = p
            for q in [(i - 1, j), (i, j - 1)]:
                if q in groups and a[q[0]][q[1]] == c:
                    other = groups[q]
                    if other != groups[p]:
                        for k, g in groups.items():
                            if g == other:
                                groups[k] = groups[p]
    blocked = set()
    for (i, j), g in groups.items():
        for y, x in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]:
            if not (0 <= y < len(a) and 0 <= x < len(a[0])) or a[y][x] == "0":
                blocked.add(g)
    return groups, blocked


def decode(s):
    a, b, c = re.fullmatch(r"(-?\d+)(?:\.(\d*?)(?:\((\d+)\))?)?", s).groups()
    sign = -1 if a.startswith("-") else 1
    scale = 10 ** len(b or "")
    value = abs(int(a)) + Fraction(int(b or 0), scale)
    if c:
        value += Fraction(int(c), scale * (10 ** len(c) - 1))
    return sign * value


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (103, 107, 111, 112, 144, 145):
        root = tree(a)
        levels = defaultdict(list)
        leaves = []

        def walk(p, d, acc):
            if p:
                levels[d].append(p.val)
                if not p.left and not p.right:
                    leaves.append((d + 1, acc + p.val))
                walk(p.left, d + 1, acc + p.val)
                walk(p.right, d + 1, acc + p.val)

        walk(root, 0, 0)
        if n == 103:
            want = [r[:: (-1 if i % 2 else 1)] for i, r in levels.items()]
        elif n == 107:
            want = list(levels.values())[::-1]
        elif n == 111:
            want = min((d for d, _ in leaves), default=0)
        elif n == 112:
            want = any(s == args[1] for _, s in leaves)
        elif n == 144:
            want = [p.val for p in nodes(root)]
        else:
            want = post(root)
        got = fn(root, *args[1:])
    elif n == 106:
        root = fn(*deepcopy(args))
        t.assertEqual([p.val for p in nodes(root, "in")], a)
        t.assertEqual(post(root), args[1])
        if expected is not None:
            t.assertEqual(serialize(root), expected)
        return
    elif n == 109:
        root = fn(linked(a)[0])

        def height(p):
            if not p:
                return 0
            l, r = height(p.left), height(p.right)
            t.assertLessEqual(abs(l - r), 1)
            return max(l, r) + 1

        height(root)
        t.assertEqual([p.val for p in nodes(root, "in")], a)
        return
    elif n == 147:
        head, source = linked(a)
        after = collect(fn(head))
        t.assertEqual(after, sorted(source, key=lambda p: p.val))
        want = sorted(a)
        got = [p.val for p in after]
    elif n == 130:
        groups, blocked = grid_components(a)
        board = deepcopy(a)
        t.assertIsNone(fn(board))
        got = board
        want = [
            ["O" if groups.get((i, j)) in blocked else "X" for j in range(len(row))]
            for i, row in enumerate(a)
        ]
    else:
        got = fn(*deepcopy(args))
        if n == 119:
            want = [math.comb(a, i) for i in range(a + 1)]
        elif n in (122, 123, 188):
            prices = args[-1]
            k = len(prices) if n == 122 else 2 if n == 123 else a

            @lru_cache(None)
            def play(i, left):
                if left == 0:
                    return 0
                return max(
                    [0]
                    + [
                        prices[b] - prices[p] + play(b + 1, left - 1)
                        for p, b in combinations(range(i, len(prices)), 2)
                    ]
                )

            want = play(0, k)
        elif n == 126:
            want = shortest(*args)
            got = sorted(got)
            if expected is not None:
                expected = sorted(expected)
        elif n == 134:
            feasible = []
            for start in range(len(a)):
                fuel = 0
                for j in range(start, start + len(a)):
                    fuel += a[j % len(a)] - args[1][j % len(a)]
                    if fuel < 0:
                        break
                else:
                    feasible.append(start)
            t.assertIn(got, feasible or [-1])
            if expected is not None:
                t.assertEqual(got, expected)
            return
        elif n == 135:
            candy = [1] * len(a)
            for i in sorted(range(len(a)), key=a.__getitem__):
                for j in (i - 1, i + 1):
                    if 0 <= j < len(a) and a[j] < a[i]:
                        candy[i] = max(candy[i], candy[j] + 1)
            want = sum(candy)
        elif n == 149:
            want = max(
                [1]
                + [
                    sum((s - x) * (v - y) == (t - y) * (u - x) for s, t in a)
                    for (x, y), (u, v) in combinations(a, 2)
                ]
            )
        elif n == 162:
            t.assertIn(got, range(len(a)))
            for i in [got - 1, got + 1]:
                if 0 <= i < len(a):
                    t.assertLess(a[i], a[got])
            return
        elif n == 164:
            b = sorted(a)
            want = max([0] + [y - x for x, y in zip(b, b[1:])])
        elif n == 165:

            def val(s):
                row = list(map(int, s.split(".")))
                while row and row[-1] == 0:
                    row.pop()
                return row

            x, y = map(val, args)
            want = (x > y) - (x < y)
        elif n == 166:
            f = Fraction(*args)
            t.assertEqual(decode(got), f)
            d = f.denominator
            for v in (2, 5):
                while d % v == 0:
                    d //= v
            t.assertEqual("(" in got, d > 1)
            t.assertEqual(got.startswith("-"), f < 0)
            if expected is not None:
                t.assertEqual(got, expected)
            return
        elif n == 168:
            t.assertRegex(got, r"^[A-Z]+$")
            t.assertEqual(
                sum((ord(c) - 64) * 26**i for i, c in enumerate(reversed(got))), a
            )
            if expected is not None:
                t.assertEqual(got, expected)
            return
        elif n == 171:
            want = sum((ord(c) - 64) * 26**i for i, c in enumerate(reversed(a)))
        elif n == 172:
            s = str(math.factorial(a))
            want = len(s) - len(s.rstrip("0"))
        elif n == 174:
            m, k = len(a), len(a[0])

            def walk(i, j, life, low):
                life += a[i][j]
                low = min(low, life)
                if (i, j) == (m - 1, k - 1):
                    return 1 - low
                return min(
                    walk(x, y, life, low)
                    for x, y in [(i + 1, j), (i, j + 1)]
                    if x < m and y < k
                )

            want = walk(0, 0, 0, 0)
        elif n == 179:
            want = max("".join(map(str, p)) for p in permutations(a)).lstrip("0") or "0"
        elif n == 187:
            freq = Counter(a[i : i + 10] for i in range(len(a) - 9))
            want = sorted(x for x, v in freq.items() if v > 1)
            got = sorted(got)
            if expected is not None:
                expected = sorted(expected)
        elif n == 190:
            want = sum(((a >> i) & 1) << (31 - i) for i in range(32))
        elif n == "LCS 01":
            want = min(i + math.ceil(a / 2**i) for i in range(20))
        elif n == "LCS 02":
            want = min(len(set(g)) for g in combinations(a, len(a) // 2))
        elif n == "LCS 03":
            groups, blocked = grid_components(a)
            want = max(
                Counter(g for g in groups.values() if g not in blocked).values(),
                default=0,
            )
        else:
            raise AssertionError(n)
    t.assertEqual(got, want)
    if expected is not None:
        t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint
    if n == 135:
        for choices in product(range(3), repeat=6):
            yield [list(choices)]
    if n == 166:
        for v in [0, 1, -1, -(2**31), 2**31 - 1]:
            for d in [1, -1, 6, -120, -(2**31)]:
                yield [v, d]
    if n in (103, 107, 109, 111, 144, 145):
        yield [[]]
    if n == 162:
        yield [[3, 2, 1, 4, 0]]
    if n == 164:
        yield [[0, 0, 10**9, 10**9]]
    if n == 168:
        for x in (1, 26, 27, 52, 702, 703, 2**31 - 1):
            yield [x]
    if n == 179:
        yield [[0, 0, 0]]
        yield [[12, 1212, 121, 12121, 1]]
    if n == "LCS 01":
        for i in range(1, 17):
            for dx in (-1, 0, 1):
                yield [2**i + dx]
    if n == "LCS 03":
        yield [["11111", "12221", "12021", "12221", "11111"]]
        yield [["11111", "12221", "12221", "12221", "11111"]]
    for _ in range(100):
        k = ri(1, 27)
        if n in (103, 106, 107, 111, 112, 144, 145):
            data = random_bst(r, k)
            if n == 106:
                root = tree(data)
                yield [[p.val for p in nodes(root, "in")], post(root)]
            else:
                row = [ri(-9, 9) if x is not None else None for x in data]
                yield [row, ri(-15, 15)] if n == 112 else [row]
        elif n == 109:
            yield [sorted(ri(-10, 10) for x in range(k))]
        elif n == 119:
            yield [ri(0, 33)]
        elif n in (122, 123, 188):
            arr = [ri(0, 21) for x in range(ri(1, 11))]
            yield [ri(1, 8), arr] if n == 188 else [arr]
        elif n == 126:
            words = ["".join(w) for w in product("abc", repeat=3)]
            yield [*r.sample(words, 2), r.sample(words, k)]
        elif n in (130, "LCS 03"):
            w, h = ri(1, 9), ri(1, 8)
            if n == 130:
                yield [[r.choices("XO", k=w) for i in range(h)]]
            else:
                yield [["".join(r.choices("011122345", k=w)) for i in range(h)]]
        elif n == 134:
            yield [[ri(0, 9) for i in range(k)] for j in range(2)]
        elif n in (135, 147):
            yield [[ri(0, 6) for i in range(k)]]
        elif n == 149:
            yield [
                [
                    list(p)
                    for p in r.sample(list(product(range(-4, 5), repeat=2)), ri(1, 14))
                ]
            ]
        elif n == 162:
            yield [r.sample(range(-30, 30), k)]
        elif n == 164:
            yield [[ri(0, ri(0, 100000)) for i in range(k)]]
        elif n == 165:
            prefix = ".".join(str(ri(0, 50)) for x in range(ri(1, 4)))
            yield [
                prefix
                + "".join("." + str(ri(0, 4)).zfill(ri(1, 4)) for x in range(ri(0, 4)))
                for _ in range(2)
            ]
        elif n == 166:
            yield [ri(-3000, 3000), ri(1, 201) * r.choice((-1, 1))]
        elif n == 168:
            yield [ri(1, 2**31 - 1)]
        elif n == 171:
            yield ["".join(r.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=ri(1, 6)))]
        elif n == 172:
            yield [ri(0, 250)]
        elif n == 174:
            w, h = ri(1, 5), ri(1, 5)
            yield [[[ri(-20, 20) for i in range(w)] for j in range(h)]]
        elif n == 179:
            yield [[ri(0, 950) for i in range(ri(1, 6))]]
        elif n == 187:
            seed = "".join(r.choices("ACGT", k=ri(1, 21)))
            yield [seed * ri(0, 5)]
        elif n == 190:
            yield [ri(0, 2**30 - 1) * 2]
        elif n == "LCS 01":
            yield [ri(1, 100000)]
        elif n == "LCS 02":
            yield [[ri(1, 8) for j in range(ri(1, 6) * 2)]]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        103,
        106,
        107,
        109,
        111,
        112,
        119,
        122,
        123,
        126,
        130,
        134,
        135,
        144,
        145,
        147,
        149,
        162,
        164,
        165,
        166,
        168,
        171,
        172,
        174,
        179,
        187,
        188,
        190,
        "LCS 01",
        "LCS 02",
        "LCS 03",
    ]
)
for key in sorted(required, key=str):
    setattr(
        CandidateTests,
        "test_" + str(key).replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )

if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
