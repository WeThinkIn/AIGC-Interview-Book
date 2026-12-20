"""Independent enumeration and graph checks of LCR dynamic programming, paths and ordering."""

import sys, random, unittest
from copy import deepcopy
from pathlib import Path
from itertools import combinations, permutations, product, pairwise
from functools import cache
from collections import defaultdict, deque

from local_batch import Batch

BATCH = Batch("lcr_f")


def components(vertices, edges):
    roots = {x: x for x in vertices}
    for u, v in edges:
        if roots[u] != roots[v]:
            new, old = roots[u], roots[v]
            roots = {k: new if value == old else value for k, value in roots.items()}
    return len(set(roots.values()))


def reversals(words):
    seen = set(words)
    pairs = []
    for w in seen:
        for a, b in combinations(range(len(w)), 2):
            s = list(w)
            s[a], s[b] = s[b], s[a]
            y = "".join(s)
            if y in seen:
                pairs.append((w, y))
    return components(seen, pairs)


def distance(start, end, neighbor, blocked):
    seen = set(blocked)
    if start in seen:
        return -1
    seen.add(start)
    q = deque([(start, 0)])
    while q:
        u, d = q.popleft()
        if u == end:
            return d
        for v in neighbor(u):
            if v not in seen:
                seen.add(v)
                q.append((v, d + 1))
    return -1


def equations(pairs, values, queries):
    g = defaultdict(dict)
    for (a, b), v in zip(pairs, values):
        g[a][b] = v
        g[b][a] = 1 / v
    for x in g:
        g[x][x] = 1
    for k in g:
        for a in g:
            for b in g:
                if k in g[a] and b in g[k] and b not in g[a]:
                    g[a][b] = g[a][k] * g[k][b]
    return [g.get(a, {}).get(b, -1) for a, b in queries]


def check(t, n, fn, args, expected, public):
    m = int(n[4:])
    a = args[0]
    got = fn(*deepcopy(args))
    if m == 91:
        want = min(
            sum(row[c] for row, c in zip(a, cs))
            for cs in product(range(3), repeat=len(a))
            if all(i != j for i, j in pairwise(cs))
        )
    elif m == 92:
        want = min(a[:i].count("1") + a[i:].count("0") for i in range(len(a) + 1))
    elif m == 94:

        @cache
        def part(s):
            return (
                -1
                if not s
                else 1
                + min(part(s[i:]) for i in range(1, len(s) + 1) if s[:i] == s[:i][::-1])
            )

        want = part(a)
    elif m == 97:
        want = sum("".join(x) == args[1] for x in combinations(a, len(args[1])))
    elif m == 100:

        def path(i, j):
            return a[i][j] + (
                min(path(i + 1, j), path(i + 1, j + 1)) if i + 1 < len(a) else 0
            )

        want = path(0, 0)
    elif m == 102:
        want = sum(
            sum(x * y for x, y in zip(a, sign)) == args[1]
            for sign in product((-1, 1), repeat=len(a))
        )
    elif m == 104:

        def collect(total):
            if total == 0:
                return 1
            return sum(collect(total - x) for x in a if x <= total)

        want = collect(args[1])
    elif m == 105:
        land = {(i, j) for i, row in enumerate(a) for j, x in enumerate(row) if x}
        want = 0
        while land:
            q = [land.pop()]
            for i, j in q:
                for p in list(land):
                    if abs(p[0] - i) + abs(p[1] - j) == 1:
                        q.append(p)
                        land.remove(p)
            want = max(want, len(q))
    elif m == 106:
        want = any(
            all(
                color[u] != color[v] for u, neighbors in enumerate(a) for v in neighbors
            )
            for color in product((0, 1), repeat=len(a))
        )
    elif m == 108:
        start, end, words = args
        want = 1 + distance(
            start,
            end,
            lambda x: (w for w in words if sum(a != b for a, b in zip(w, x)) == 1),
            [],
        )
    elif m == 109:

        def near(x):
            for factor in (1, 10, 100, 1000):
                d = x // factor % 10
                for s in [-1, 1]:
                    yield x + ((d + s) % 10 - d) * factor

        want = distance(0, int(args[1]), near, map(int, a))
    elif m == 110:
        expanded = [[0]]
        want = []
        for path in expanded:
            if path[-1] == len(a) - 1:
                want.append(path)
            else:
                expanded.extend(path + [v] for v in a[path[-1]])
        want = sorted(want)
        got = sorted(got)
        if expected:
            expected = sorted(expected)
    elif m == 111:
        ref = equations(*args)
        t.assertEqual(len(got), len(ref))
        for i, v in enumerate(got):
            t.assertAlmostEqual(v, ref[i], delta=1e-5)
            if expected is not None:
                t.assertAlmostEqual(v, expected[i], delta=1e-5)
        return
    elif m == 112:

        @cache
        def longest(i, j):
            return 1 + max(
                (
                    longest(u, v)
                    for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                    if 0 <= u < len(a) and 0 <= v < len(a[0]) and a[u][v] > a[i][j]
                ),
                default=0,
            )

        want = max(longest(i, j) for i in range(len(a)) for j in range(len(a[0])))
    elif m == 113:
        ok = lambda p: all(p.index(y) < p.index(x) for x, y in args[1])
        if got:
            t.assertCountEqual(got, range(a))
            t.assertTrue(ok(got))
        else:
            t.assertFalse(any(ok(p) for p in permutations(range(a))))
        return
    elif m == 114:
        letters = set("".join(a))

        def valid(p):
            return sorted(a, key=lambda w: [p.index(c) for c in w]) == a

        if got:
            t.assertCountEqual(got, letters)
            t.assertTrue(valid(got))
        else:
            t.assertFalse(any(valid(p) for p in permutations(letters)))
        return
    elif m == 115:

        def valid(p):
            return all(
                all(p.index(u) < p.index(v) for u, v in pairwise(seq))
                for seq in args[1]
            )

        want = set(a) == {x for seq in args[1] for x in seq} and [
            list(p) for p in permutations(a) if valid(p)
        ] == [a]
    elif m == 116:
        want = components(
            range(len(a)),
            [(i, j) for i, row in enumerate(a) for j, edge in enumerate(row) if edge],
        )
    elif m == 117:
        want = reversals(a)
    elif m == 118:
        want = next(
            a[i]
            for i in reversed(range(len(a)))
            if components(range(1, len(a) + 1), a[:i] + a[i + 1 :]) == 1
        )
    elif m == 168:
        want = sorted(
            {
                2**x * 3**y * 5**z
                for x in range(32)
                for y in range(21)
                for z in range(15)
            }
        )[a - 1]
    else:
        raise AssertionError(m)
    t.assertEqual(got, want, args)
    if expected is not None:
        t.assertEqual(got, expected)


def generate(n):
    m = int(n[4:])
    r = random.Random(7130 + m)
    ri = r.randint

    def word(k, abc="abc"):
        return "".join(r.choices(abc, k=k))

    def nums(k, a, b):
        return [ri(a, b) for _ in range(k)]

    if m == 168:
        for x in [1, 2, 3, 4, 5, 7, 11, 32, 80, 1101, 1690]:
            yield [x]
        return
    for _ in range({109: 25, 113: 45, 115: 50}.get(m, 85)):
        k = ri(1, 7)
        if m == 91:
            yield [[nums(3, 1, 20) for i in range(k)]]
        elif m == 92:
            yield [word(ri(1, 100), "01")]
        elif m == 94:
            yield [word(ri(1, 22))]
        elif m == 97:
            yield [word(ri(1, 14)), word(k)]
        elif m == 100:
            yield [[nums(i + 1, -10, 10) for i in range(k)]]
        elif m == 102:
            yield [nums(ri(1, 11), 0, 8), ri(-15, 15)]
        elif m == 104:
            yield [r.sample(range(1, 12), k), ri(1, 12)]
        elif m == 105:
            w = ri(1, 10)
            yield [[nums(w, 0, 1) for i in range(k)]]
        elif m in (106, 116):
            g = [[0] * k for i in range(k)]
            for x, y in combinations(range(k), 2):
                g[x][y] = g[y][x] = ri(0, 1)
            if m == 116:
                for x in range(k):
                    g[x][x] = 1
                yield [g]
            else:
                yield [[[v for v, b in enumerate(row) if b] for row in g]]
        elif m == 108:
            pool = ["".join(p) for p in product("abc", repeat=3)]
            yield [*r.sample(pool, 2), r.sample(pool, ri(1, len(pool)))]
        elif m == 109:
            target = ri(0, 9999)
            yield [
                [f"{x:04d}" for x in r.sample(range(10000), ri(1, 250)) if x != target],
                f"{target:04d}",
            ]
        elif m == 110:
            yield [[[j for j in range(i + 1, k + 1) if ri(0, 1)] for i in range(k + 1)]]
        elif m == 111:
            vars = list("abcdefgh")[: k + 1]
            vals = dict(zip(vars, nums(len(vars), 1, 10)))
            pairs = list(combinations(vars, 2))
            r.shuffle(pairs)
            pairs = pairs[: ri(1, len(pairs))]
            yield [
                list(map(list, pairs)),
                [vals[x] / vals[y] for x, y in pairs],
                [[r.choice(vars + ["z"]), r.choice(vars + ["z"])] for i in range(15)],
            ]
        elif m == 112:
            w = ri(1, 8)
            yield [[nums(w, 0, 20) for i in range(k)]]
        elif m == 113:
            pairs = list(permutations(range(k), 2))
            yield [k, list(map(list, r.sample(pairs, ri(0, len(pairs)))))]
        elif m == 114:
            yield [[word(ri(1, 5), "abcd") for _ in range(k)]]
        elif m == 115:
            a = r.sample(range(1, k + 1), k)
            yield [
                a,
                [
                    [a[j] for j in sorted(r.sample(range(k), ri(1, k)))]
                    for _ in range(ri(1, 6))
                ],
            ]
        elif m == 117:
            s = word(k)
            yield [["".join(r.sample(s, k)) for i in range(ri(1, 13))]]
        elif m == 118:
            size = k + 2
            edges = {(ri(1, j - 1), j) for j in range(2, size + 1)}
            edges.add(
                r.choice(sorted(set(combinations(range(1, size + 1), 2)) - edges))
            )
            lst = list(map(list, sorted(edges)))
            r.shuffle(lst)
            yield [lst]
        else:
            raise AssertionError(m)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        "LCR 091",
        "LCR 092",
        "LCR 094",
        "LCR 097",
        "LCR 100",
        "LCR 102",
        "LCR 104",
        "LCR 105",
        "LCR 106",
        "LCR 108",
        "LCR 109",
        "LCR 110",
        "LCR 111",
        "LCR 112",
        "LCR 113",
        "LCR 114",
        "LCR 115",
        "LCR 116",
        "LCR 117",
        "LCR 118",
        "LCR 168",
    ]
)
for key in sorted(required):
    setattr(
        CandidateTests,
        "test_" + str(key).replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )

if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
