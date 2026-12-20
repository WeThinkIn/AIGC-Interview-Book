"""CN samples and independent small-case oracles, twentythird group."""

import sys, unittest, random, math, re
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import (
    combinations,
    permutations,
    product,
    groupby,
    accumulate,
    chain,
    combinations_with_replacement,
)
from pathlib import Path
from functools import lru_cache, reduce
from fractions import Fraction

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode, ListNode
from test_tenth import segments

BATCH = Batch("twentythird", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from decimal import Decimal
from operator import and_


def design(t, n, fn, ops, ps):
    obj = fn(*ps[0])
    out = [None]
    if n == 2241:
        stock = [0] * 5
    elif n == 2276:
        covered = set()
    elif n == 2286:
        rows, seats = ps[0]
        free = [seats] * rows
    else:
        text = ""
        cursor = 0
    for op, p in zip(ops[1:], ps[1:], strict=True):
        got = getattr(obj, op)(*deepcopy(p))
        want = None
        if n == 2241:
            if op == "deposit":
                stock = [x + y for x, y in zip(stock, p[0])]
            else:
                amount = p[0]
                take = [0] * 5
                for i, denom in enumerate([20, 50, 100, 200, 500][::-1]):
                    while take[4 - i] < stock[4 - i] and denom <= amount:
                        take[4 - i] += 1
                        amount -= denom
                if amount:
                    want = [-1]
                else:
                    stock = [x - y for x, y in zip(stock, take)]
                    want = take
        elif n == 2276:
            if op == "add":
                covered.update(range(p[0], p[1] + 1))
            else:
                want = len(covered)
            t.assertEqual(obj.count(), len(covered))
        elif n == 2286:
            k, upper = p
            if op == "gather":
                want = []
                for i in range(upper + 1):
                    if free[i] >= k:
                        want = [i, seats - free[i]]
                        free[i] -= k
                        break
            else:
                want = sum(free[: upper + 1]) >= k
                if want:
                    for i in range(upper + 1):
                        x = min(free[i], k)
                        k -= x
                        free[i] -= x
        else:
            value = p[0]
            if op == "addText":
                text = text[:cursor] + value + text[cursor:]
                cursor += len(value)
            elif op == "deleteText":
                want = min(cursor, value)
                text = text[: cursor - want] + text[cursor:]
                cursor -= want
            else:
                cursor = max(
                    0,
                    min(len(text), cursor + (-value if op == "cursorLeft" else value)),
                )
                want = text[:cursor][-10:]
        t.assertEqual(got, want, (op, p))
        out.append(got)
    return out


def escape(grid):
    m, n = len(grid), len(grid[0])
    cells = {(i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x != 2}
    fire = {p for p in cells if grid[p[0]][p[1]]}

    def adj(coords):
        return {(x + u, y + v) for x, y in coords for u, v in DIRS} & cells

    def possible(flames):
        here = {(0, 0)} - flames
        seen = here.copy()
        while here:
            here = adj(here) - flames - seen
            if (m - 1, n - 1) in here:
                return True
            seen |= here
            flames = flames | adj(flames)
            here -= flames
        return False

    for wait in range(m * n + 1):
        if not possible(fire):
            return wait - 1
        nxt = fire | adj(fire)
        if nxt == fire:
            return 10**9
        fire = nxt
    raise AssertionError(grid)


def collision(s):
    cars = {2 * i: "LSR".index(c) - 1 for i, c in enumerate(s)}
    total = 0
    for _ in range(2 * len(s)):
        groups = defaultdict(list)
        for x, v in cars.items():
            groups[x + v].append(v)
        cars = {}
        for x, values in groups.items():
            if len(values) == 1:
                cars[x] = values[0]
            else:
                total += sum(v != 0 for v in values)
                cars[x] = 0
    return total


def allocations(k, n):
    if n == 1:
        yield [k]
    else:
        for x in range(k + 1):
            for p in allocations(k - x, n - 1):
                yield [x] + p


def check(t, n, fn, args, expected, public):
    a, *rest = args
    if n in (2241, 2276, 2286, 2296):
        result = design(t, n, fn, *args)
        if public:
            t.assertEqual(result, expected)
        return
    if n in (2236, 2265):
        got = fn(tree(a))
    else:
        got = fn(*deepcopy(args))
    if n == 2212:
        b = rest[0]
        t.assertEqual(len(got), 12)
        t.assertTrue(all(type(x) == int and x >= 0 for x in got))
        t.assertEqual(sum(got), a)
        score = sum(i for i in range(12) if got[i] > b[i])
        want = max(
            sum(p) for p in subsets(range(1, 12)) if sum(b[i] + 1 for i in p) <= a
        )
        t.assertEqual(score, want)
        return
    if n == 2232:
        left, right = a.split("+")
        possible = {}
        for i in range(len(left)):
            for j in range(len(right)):
                p = left[:i]
                q = left[i:]
                x = right[: j + 1]
                y = right[j + 1 :]
                possible[p + "(" + q + "+" + x + ")" + y] = (
                    int(p or 1) * (int(q) + int(x)) * int(y or 1)
                )
        t.assertIn(got, possible)
        t.assertEqual(possible[got], min(possible.values()))
        return

    def verify(want):
        if n == 2215:
            t.assertEqual(len(got), 2)
            for x, y in zip(got, want):
                t.assertCountEqual(x, y)
        else:
            t.assertEqual(got, want, args)

    if public:
        verify(expected)
        return
    if n == 2201:
        artifacts, dug = rest
        want = sum(
            (x2 - x1 + 1) * (y2 - y1 + 1)
            == sum(x1 <= x <= x2 and y1 <= y <= y2 for x, y in dug)
            for x1, y1, x2, y2 in artifacts
        )
    elif n == 2202:
        q = {(tuple(a), ())}
        for _ in range(rest[0]):
            nxt = set()
            for st, pool in q:
                if st:
                    nxt.add((st[1:], tuple(sorted(pool + (st[0],)))))
                for j, x in enumerate(pool):
                    nxt.add(((x,) + st, pool[:j] + pool[j + 1 :]))
            q = nxt
        want = max((st[0] for st, p in q if st), default=-1)
    elif n == 2203:
        edges, s1, s2, z = rest

        def ok(es):
            seen = {z}
            for _ in range(a):
                seen.update(u for u, v, w in es if v in seen)
            return s1 in seen and s2 in seen

        want = min(
            (sum(e[2] for e in es) for es in subsets(edges) if ok(es)), default=-1
        )
    elif n == 2206:
        x = sorted(a)
        want = x[::2] == x[1::2]
    elif n == 2207:
        p = rest[0]
        want = max(
            sum(x + y == p for x, y in combinations(a[:i] + ch + a[i:], 2))
            for i in range(len(a) + 1)
            for ch in p
        )
    elif n == 2208:
        reductions = sorted(
            (Fraction(x, 2**i) for x in a for i in range(1, len(a) + 1)), reverse=True
        )
        want = next(
            i for i, v in enumerate(accumulate(reductions), 1) if 2 * v >= sum(a)
        )
    elif n == 2209:
        k, length = rest
        want = min(
            sum(
                ch == "1" and all(not i <= j < i + length for i in starts)
                for j, ch in enumerate(a)
            )
            for starts in combinations_with_replacement(range(len(a) - length + 1), k)
        )
    elif n == 2210:
        v = [x for x, _ in groupby(a)]
        want = sum((x < y > z or x > y < z) for x, y, z in zip(v, v[1:], v[2:]))
    elif n == 2211:
        want = collision(a)
    elif n == 2215:
        want = [
            [x for x in set(a) if x not in rest[0]],
            [x for x in set(rest[0]) if x not in a],
        ]
    elif n == 2216:
        want = len(a) - max(
            len(p)
            for p in subsets(a)
            if len(p) % 2 == 0 and all(x != y for x, y in zip(p[::2], p[1::2]))
        )
    elif n == 2217:
        k = rest[0]
        p = [x for x in range(10 ** (k - 1), 10**k) if str(x) == str(x)[::-1]]
        want = [p[i - 1] if i <= len(p) else -1 for i in a]
    elif n == 2218:
        want = max(
            sum(sum(row[:i]) for row, i in zip(a, take))
            for take in product(*(range(len(row) + 1) for row in a))
            if sum(take) == rest[0]
        )
    elif n == 2220:
        want = sum(x != y for x, y in zip(f"{a:032b}", f"{rest[0]:032b}"))
    elif n == 2221:
        v = a
        while len(v) > 1:
            v = [(x + y) % 10 for x, y in zip(v, v[1:])]
        want = v[0]
    elif n == 2222:
        want = sum(x != y and y != z for x, y, z in combinations(a, 3))
    elif n == 2223:
        want = sum(
            a[:i] == a[j : i + j]
            for j in range(len(a))
            for i in range(1, len(a) - j + 1)
        )
    elif n == 2224:

        def minutes(x):
            return int(x[0:2]) * 60 + int(x[3:5])

        k = minutes(rest[0]) - minutes(a)
        dp = [0]
        for i in range(1, k + 1):
            dp.append(1 + min(dp[i - j] for j in (1, 5, 15, 60) if i >= j))
        want = dp[-1]
    elif n == 2225:
        p = set(chain.from_iterable(a))
        lost = [y for x, y in a]
        want = [sorted(x for x in p if lost.count(x) == i) for i in range(2)]
    elif n == 2226:
        want = max(
            (x for x in range(1, max(a) + 1) if sum(y // x for y in a) >= rest[0]),
            default=0,
        )
    elif n == 2231:
        want = max(
            int("".join(p))
            for p in permutations(str(a))
            if all((int(x) - int(y)) % 2 == 0 for x, y in zip(str(a), p))
        )
    elif n == 2233:
        want = (
            max(
                math.prod(x + y for x, y in zip(a, d))
                for d in allocations(rest[0], len(a))
            )
            % 1000000007
        )
    elif n == 2234:
        k, threshold, full, partial = rest

        def value(d):
            missing = [x + y for x, y in zip(a, d) if x + y < threshold]
            return (len(a) - len(missing)) * full + min(missing, default=0) * partial

        want = max(value(d) for d in allocations(k, len(a) + 1))
    elif n == 2235:
        want = sum(args)
    elif n == 2236:
        want = sum(a[1:]) == a[0]
    elif n == 2239:
        want = next(x for x in sorted(a, reverse=True) if abs(x) == min(map(abs, a)))
    elif n == 2240:
        x, y = rest
        want = sum(
            i * x + j * y <= a for i in range(a // x + 1) for j in range(a // y + 1)
        )
    elif n == 2242:
        edges = {tuple(sorted(p)) for p in rest[0]}
        want = max(
            (
                sum(a[x] for x in path)
                for path in permutations(range(len(a)), 4)
                if all(tuple(sorted(x)) in edges for x in zip(path, path[1:]))
            ),
            default=-1,
        )
    elif n == 2243:
        k = rest[0]
        want = a
        while len(want) > k:
            groups = [0] * ((len(want) + k - 1) // k)
            for i, c in enumerate(want):
                groups[i // k] += int(c)
            want = "".join(map(str, groups))
    elif n == 2244:
        ways = [0, 100, 1, 1]
        for i in range(4, len(a) + 1):
            ways.append(1 + min(ways[i - 2], ways[i - 3]))
        want = sum(ways[a.count(x)] for x in set(a))
        if want >= 100:
            want = -1
    elif n == 2245:
        want = 0
        for i, row in enumerate(a):
            for j, x in enumerate(row):
                for u in range(len(a)):
                    for v in range(len(row)):
                        p = math.prod(
                            a[t][j] for t in range(min(u, i), max(u, i) + 1)
                        ) * math.prod(
                            row[t] for t in range(min(v, j), max(v, j) + 1) if t != j
                        )
                        want = max(want, len(str(p)) - len(str(p).rstrip("0")))
    elif n == 2246:
        s = rest[0]
        graph = [[] for x in a]
        for i, p in enumerate(a):
            if p != -1 and s[i] != s[p]:
                graph[i].append(p)
                graph[p].append(i)
        want = 0
        for start in range(len(s)):
            q = [(start, -1, 1)]
            for x, parent, length in q:
                want = max(want, length)
                q.extend((v, x, length + 1) for v in graph[x] if v != parent)
    elif n == 2248:
        want = sorted(x for x in a[0] if all(x in row for row in a))
    elif n == 2249:
        want = sum(
            any((x - i) ** 2 + (y - j) ** 2 <= r * r for x, y, r in a)
            for i in range(21)
            for j in range(21)
        )
    elif n == 2250:
        want = [sum(w >= x and h >= y for w, h in a) for x, y in rest[0]]
    elif n == 2251:
        want = [sum(l <= v <= r for l, r in a) for v in rest[0]]
    elif n == 2255:
        want = sum(rest[0][: len(w)] == w for w in a)
    elif n == 2256:

        def avg(x):
            return sum(x) // max(len(x), 1)

        want = min(range(len(a)), key=lambda i: abs(avg(a[: i + 1]) - avg(a[i + 1 :])))
    elif n == 2257:
        width, g, walls = rest
        guards = set(map(tuple, g))
        obstacles = set(map(tuple, walls))

        def visible(i, j):
            for u, v in DIRS:
                x, y = i + u, j + v
                while 0 <= x < a and 0 <= y < width and (x, y) not in obstacles:
                    if (x, y) in guards:
                        return True
                    x += u
                    y += v
            return False

        want = sum(
            (i, j) not in guards | obstacles and not visible(i, j)
            for i in range(a)
            for j in range(width)
        )
    elif n == 2258:
        want = escape(a)
    elif n == 2259:
        want = max(a[:i] + a[i + 1 :] for i, x in enumerate(a) if x == rest[0])
    elif n == 2260:
        want = min((len(p) for p in segments(a) if len(p) > len(set(p))), default=-1)
    elif n == 2261:
        k, p = rest
        want = len({tuple(x) for x in segments(a) if sum(v % p == 0 for v in x) <= k})
    elif n == 2262:
        want = sum(len(set(x)) for x in segments(a))
    elif n == 2265:
        root = tree(a)
        want = 0
        for node in nodes(root):
            v = nodes(node)
            want += node.val == sum(q.val for q in v) // len(v)
    elif n == 2266:
        want = 0
        for cuts in subsets(range(1, len(a))):
            points = (0,) + cuts + (len(a),)
            want += all(
                j - i <= (4 if a[i] in "79" else 3) and len(set(a[i:j])) == 1
                for i, j in zip(points, points[1:])
            )
    elif n == 2267:

        def good(i, j, bal):
            bal += 1 if a[i][j] == "(" else -1
            if bal < 0:
                return False
            if i == len(a) - 1 and j == len(a[0]) - 1:
                return bal == 0
            return (
                i + 1 < len(a)
                and good(i + 1, j, bal)
                or j + 1 < len(a[0])
                and good(i, j + 1, bal)
            )

        want = good(0, 0, 0)
    elif n == 2269:
        k = rest[0]
        want = sum(
            int(x) != 0 and a % int(x) == 0 for x in segments(str(a)) if len(x) == k
        )
    elif n == 2270:
        want = sum(sum(a[:i]) >= sum(a[i:]) for i in range(1, len(a)))
    elif n == 2271:
        white = {i for l, r in a for i in range(l, r + 1)}
        want = max(
            sum(x in white for x in range(i, i + rest[0]))
            for i in range(1, max(white) + 1)
        )
    elif n == 2272:
        want = max(
            max(Counter(s).values()) - min(Counter(s).values()) for s in segments(a)
        )
    elif n == 2273:
        want = a[:]
        for i in range(len(a) - 1, 0, -1):
            if Counter(want[i]) == Counter(want[i - 1]):
                want.pop(i)
    elif n == 2274:
        want = max(
            (
                len(list(g))
                for good, g in groupby(
                    range(a, rest[0] + 1), lambda x: x not in rest[1]
                )
                if good
            ),
            default=0,
        )
    elif n == 2275:
        want = max(len(p) for p in subsets(a) if p and reduce(and_, p))
    elif n == 2278:
        want = int(Fraction(100 * sum(x == rest[0] for x in a), len(a)))
    elif n == 2279:
        rocks, k = rest
        want = max(
            len(s)
            for s in subsets(range(len(a)))
            if sum(a[i] - rocks[i] for i in s) <= k
        )
    elif n == 2280:
        x = sorted(a)
        slopes = [Fraction(v - y, u - i) for (i, y), (u, v) in zip(x, x[1:])]
        want = len(list(groupby(slopes)))
    elif n == 2281:
        want = sum(min(s) * sum(s) for s in segments(a)) % 1000000007
    elif n == 2283:
        want = all(a.count(str(i)) == int(s) for i, s in enumerate(a))
    elif n == 2284:
        senders = rest[0]
        want = max(
            set(senders),
            key=lambda name: (
                sum(len(s.split()) for s, x in zip(a, senders) if name == x),
                name,
            ),
        )
    elif n == 2285:
        want = max(
            sum(p[i] + p[j] for i, j in rest[0]) for p in permutations(range(1, a + 1))
        )
    elif n == 2287:
        want = 0
        pool = Counter(a)
        need = Counter(rest[0])
        while need <= pool:
            want += 1
            pool -= need
    elif n == 2288:

        def price(w):
            if not re.fullmatch(r"\$[0-9]+", w):
                return w
            return "$" + format(Decimal(w[1:]) * (100 - rest[0]) / 100, ".2f")

        want = " ".join(map(price, a.split()))
    elif n == 2289:
        want = 0
        while a != sorted(a):
            want += 1
            a = a[:1] + [y for x, y in zip(a, a[1:]) if x <= y]
    elif n == 2290:
        h, w = len(a), len(a[0])
        d = [[1000] * w for _ in range(h)]
        d[0][0] = 0
        for _ in range(w * h):
            for i in range(h):
                for j in range(w):
                    for x, y in DIRS:
                        if 0 <= i + x < h and 0 <= j + y < w:
                            d[i + x][j + y] = min(
                                d[i + x][j + y], d[i][j] + a[i + x][j + y]
                            )
        want = d[-1][-1]
    elif n == 2293:

        def game(lo, hi, op):
            if hi - lo == 1:
                return a[lo]
            mid = (lo + hi) // 2
            return op(game(lo, mid, min), game(mid, hi, max))

        want = game(0, len(a), min)
    elif n == 2294:

        @lru_cache(None)
        def partition(remaining):
            if not remaining:
                return 0
            return 1 + min(
                partition(tuple(x for x in remaining if x not in s))
                for s in subsets(remaining)
                if s and remaining[0] in s and max(s) - min(s) <= rest[0]
            )

        want = partition(tuple(set(a)))
    elif n == 2295:
        want = a[:]
        for x, y in rest[0]:
            want[want.index(x)] = y
    elif n == 2299:
        want = (
            len(a) >= 8
            and all(
                re.search(p, a) for p in ("[a-z]", "[A-Z]", "[0-9]", "[^a-zA-Z0-9]")
            )
            and all(x != y for x, y in zip(a, a[1:]))
        )
    elif n == 2300:
        want = [sum(x * y >= rest[1] for y in rest[0]) for x in a]
    else:
        raise AssertionError(n)
    verify(want)


def generate(n):
    r = random.Random(91000 + n)
    ri = r.randint

    def nums(k, lo=1, hi=12):
        return [ri(lo, hi) for _ in range(k)]

    def word(k, abc="abc"):
        return "".join(r.choices(abc, k=k))

    for _ in range(80):
        size = ri(4, 9)
        m, h = ri(1, 5), ri(1, 5)
        a = nums(size)
        if n == 2201:
            k = ri(2, 6)
            cells = list(product(range(k), repeat=2))
            used = set()
            artifacts = []
            for i, j in r.sample(cells, ri(1, len(cells))):
                x = ri(i, min(k - 1, i + 1))
                y = ri(j, min(k - 1, j + 1))
                q = set(product(range(i, x + 1), range(j, y + 1)))
                if not used & q:
                    used |= q
                    artifacts.append([i, j, x, y])
            yield [k, artifacts, list(map(list, r.sample(cells, ri(1, len(cells)))))]
        elif n == 2202:
            yield [a[:m], ri(0, 10)]
        elif n == 2203:
            k = ri(3, 7)
            yield [
                k,
                [r.sample(range(k), 2) + [ri(1, 12)] for _ in range(ri(1, 8))],
                *r.sample(range(k), 3),
            ]
        elif n == 2206:
            yield [nums(2 * m, 1, 4)]
        elif n == 2207:
            yield [word(size), word(2)]
        elif n in (2208, 2210, 2244, 2275, 2281, 2289):
            yield [a]
        elif n == 2209:
            yield [word(size, "01"), ri(1, 4), ri(1, size)]
        elif n == 2211:
            yield [word(size, "RLS")]
        elif n == 2212:
            targets = nums(12, 0, 2)
            yield [sum(targets), targets]
        elif n == 2215:
            yield [a, nums(size)]
        elif n == 2216:
            yield [nums(size, 0, 3)]
        elif n == 2217:
            yield [nums(size, 1, 120), ri(1, 4)]
        elif n == 2218:
            piles = [nums(ri(1, 4)) for _ in range(m)]
            yield [piles, ri(1, sum(map(len, piles)))]
        elif n == 2220:
            yield nums(2, 0, 10**9)
        elif n == 2221:
            yield [nums(size, 0, 9)]
        elif n == 2222:
            yield [word(size, "01")]
        elif n in (2223, 2262, 2272):
            yield [word(size, "aabc")]
        elif n == 2224:
            times = sorted(nums(2, 0, 1439))
            yield [f"{t // 60:02}:{t % 60:02}" for t in times]
        elif n == 2225:
            allpairs = list(permutations(range(1, size + 1), 2))
            yield [list(map(list, r.sample(allpairs, size)))]
        elif n == 2226:
            yield [a, ri(1, sum(a) + 10)]
        elif n == 2231:
            yield [ri(1, 99999)]
        elif n == 2232:
            yield [word(m, "123456789") + "+" + word(h, "123456789")]
        elif n == 2233:
            yield [nums(m, 0, 7), ri(1, 6)]
        elif n == 2234:
            yield [nums(m, 1, 8), ri(1, 7), ri(1, 10), ri(1, 15), ri(1, 15)]
        elif n == 2235:
            yield nums(2, -100, 100)
        elif n == 2236:
            yield [nums(3, -3, 3)]
        elif n == 2239:
            yield [nums(size, -10, 10)]
        elif n == 2240:
            yield [ri(1, 100), m, h]
        elif n in (2241, 2276, 2286, 2296):
            ops = [
                {
                    2241: "ATM",
                    2276: "CountIntervals",
                    2286: "BookMyShow",
                    2296: "TextEditor",
                }[n]
            ]
            args = [[m, h] if n == 2286 else []]
            for j in range(45):
                if n == 2241:
                    op = r.choice(["deposit", "withdraw", "withdraw"])
                    param = [nums(5, 0, 3)] if op == "deposit" else [ri(1, 200) * 10]
                elif n == 2276:
                    op = r.choice(["count", "add", "add"])
                    param = sorted(nums(2, 1, 100)) if op == "add" else []
                elif n == 2286:
                    op = r.choice(["gather", "scatter"])
                    param = [ri(1, h + 2), ri(0, m - 1)]
                else:
                    op = r.choice(
                        [
                            "addText",
                            "addText",
                            "deleteText",
                            "cursorLeft",
                            "cursorRight",
                        ]
                    )
                    param = [word(ri(1, 20))] if op == "addText" else [ri(1, 15)]
                ops.append(op)
                args.append(param)
            yield [ops, args]
        elif n == 2242:
            yield [a, [list(p) for p in combinations(range(size), 2) if ri(0, 1)]]
        elif n == 2243:
            yield [word(size * 2, "019325698748"), ri(2, 6)]
        elif n == 2245:
            yield [[nums(h, 1, 1000) for _ in range(m)]]
        elif n == 2246:
            yield [[-1] + [ri(0, i - 1) for i in range(1, size)], word(size)]
        elif n == 2248:
            yield [[r.sample(range(1, 12), ri(1, 10)) for _ in range(m)]]
        elif n == 2249:
            q = []
            for _ in a:
                x, y = nums(2, 1, 10)
                q.append([x, y, ri(1, min(x, y))])
            yield [q]
        elif n == 2250:
            yield [
                list(
                    map(list, r.sample(list(product(range(1, 10), range(1, 8))), size))
                )
                for _ in range(2)
            ]
        elif n == 2251:
            yield [[sorted(nums(2)) for _ in a], nums(size)]
        elif n == 2255:
            yield [[word(ri(1, 5)) for _ in a], word(size)]
        elif n == 2256:
            yield [nums(size, 0, 10)]
        elif n == 2257:
            q = list(map(list, product(range(m + 1), range(h + 1))))
            r.shuffle(q)
            k = ri(2, len(q))
            i = ri(1, k - 1)
            yield [m + 1, h + 1, q[:i], q[i:k]]
        elif n in (2258, 2290):
            g = [
                r.choices([0, 0, 0, 0, 2, 1] if n == 2258 else [0, 1], k=h + 1)
                for _ in range(m + 1)
            ]
            g[0][0] = g[-1][-1] = 0
            yield [g]
        elif n == 2259:
            digits = word(size, "12345")
            yield [digits, r.choice(digits)]
        elif n == 2260:
            yield [nums(size, 0, 5)]
        elif n == 2261:
            yield [a, ri(1, size), ri(1, 5)]
        elif n == 2265:
            yield [nums(size, 0, 6)]
        elif n == 2266:
            yield [word(size, "2227779")]
        elif n == 2267:
            yield [[list(word(h, "()")) for _ in range(m)]]
        elif n == 2269:
            v = ri(1, 10**8)
            yield [v, ri(1, len(str(v)))]
        elif n == 2270:
            yield [nums(size, -6, 6)]
        elif n == 2271:
            v = sorted(r.sample(range(1, 35), 2 * m))
            q = [list(x) for x in zip(v[::2], v[1::2])]
            r.shuffle(q)
            yield [q, ri(1, 20)]
        elif n == 2273:
            yield [[word(2, "ab") for _ in a]]
        elif n == 2274:
            yield [1, size, r.sample(range(1, size + 1), ri(1, size))]
        elif n == 2278:
            yield [word(size), word(1)]
        elif n == 2279:
            yield [a, [ri(0, x) for x in a], ri(1, 18)]
        elif n == 2280:
            yield [[[x, ri(1, 16)] for x in r.sample(range(1, 100), m)]]
        elif n == 2283:
            yield [word(size, "0123456789")]
        elif n == 2284:
            yield [[" ".join([word(2)] * x) for x in a], list(word(size, "abcABC"))]
        elif n == 2285:
            k = m + 1
            roads = list(combinations(range(k), 2))
            yield [k, list(map(list, r.sample(roads, ri(1, len(roads)))))]
        elif n == 2287:
            yield [word(size), word(ri(1, 4))]
        elif n == 2288:
            yield [
                " ".join(
                    r.choices(
                        [
                            "$123",
                            "$",
                            "1",
                            "$1a",
                            "x$5",
                            "$9999999999",
                            "$$2",
                            "abc",
                            "1$24",
                        ],
                        k=size,
                    )
                ),
                ri(0, 100),
            ]
        elif n == 2293:
            yield [nums(2 ** ri(0, 6))]
        elif n == 2294:
            yield [a, ri(0, 6)]
        elif n == 2295:
            pool = list(range(1, 20))
            r.shuffle(pool)
            orig = pool[:size]
            arr = orig[:]
            free = pool[size:]
            ops = []
            for j in range(12):
                i = ri(0, size - 1)
                q = ri(0, len(free) - 1)
                ops.append([arr[i], free[q]])
                arr[i], free[q] = free[q], arr[i]
            yield [orig, ops]
        elif n == 2299:
            yield [word(ri(5, 15), "aAbBqCX26!&*()^+")]
        elif n == 2300:
            yield [a, nums(size), ri(1, 140)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        2201,
        2202,
        2203,
        2206,
        2207,
        2208,
        2209,
        2210,
        2211,
        2212,
        2215,
        2216,
        2217,
        2218,
        2220,
        2221,
        2222,
        2223,
        2224,
        2225,
        2226,
        2231,
        2232,
        2233,
        2234,
        2235,
        2236,
        2239,
        2240,
        2241,
        2242,
        2243,
        2244,
        2245,
        2246,
        2248,
        2249,
        2250,
        2251,
        2255,
        2256,
        2257,
        2258,
        2259,
        2260,
        2261,
        2262,
        2265,
        2266,
        2267,
        2269,
        2270,
        2271,
        2272,
        2273,
        2274,
        2275,
        2276,
        2278,
        2279,
        2280,
        2281,
        2283,
        2284,
        2285,
        2286,
        2287,
        2288,
        2289,
        2290,
        2293,
        2294,
        2295,
        2296,
        2299,
        2300,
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
