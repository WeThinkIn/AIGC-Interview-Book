"""CN samples and independent small-case oracles, twentyfifth group."""

import sys, unittest, random, math, heapq, string
from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations, product, accumulate, chain
from pathlib import Path
from functools import lru_cache, reduce

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode, ListNode, linked, collect
from test_lcr_a import random_bst
from test_core import serialize
from test_tenth import segments

BATCH = Batch("twentyfifth", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from operator import xor, and_, or_
from datetime import date, timedelta


def design(t, n, fn, ops, ps):
    obj = fn(*deepcopy(ps[0]))
    out = [None]
    if n == 2408:
        tables = {x: [] for x in ps[0][0]}
        widths = dict(zip(*ps[0]))
    else:
        uploaded = set()
    for op, p in zip(ops[1:], ps[1:], strict=True):
        got = getattr(obj, op)(*deepcopy(p))
        want = None
        if n == 2408:
            name, *args = p
            rows = tables.get(name, [])
            if op == "ins":
                want = name in tables and len(args[0]) == widths[name]
                if want:
                    rows.append(args[0])
            if op == "rmv":
                if 1 <= args[0] <= len(rows):
                    rows[args[0] - 1] = None
            if op == "sel":
                i, j = args
                want = (
                    rows[i - 1][j - 1]
                    if 1 <= i <= len(rows) and rows[i - 1] and 1 <= j <= widths[name]
                    else "<null>"
                )
            if op == "exp":
                want = [
                    str(i) + "," + ",".join(row)
                    for i, row in enumerate(rows, 1)
                    if row is not None
                ]
        else:
            if op == "upload":
                uploaded.add(p[0])
            if op == "longest":
                want = next(x for x in range(1, ps[0][0] + 2) if x not in uploaded) - 1
        t.assertEqual(got, want, (op, p))
        out.append(got)
    return out


def parts(n, edges):
    remaining = set(range(n))
    while remaining:
        q = [remaining.pop()]
        for x in q:
            for a, b in edges:
                if a == x and b in remaining:
                    q.append(b)
                    remaining.remove(b)
                elif b == x and a in remaining:
                    q.append(a)
                    remaining.remove(a)
        yield q


def swap_cost(a, b):
    src = tuple(a)
    seen = {src: 0}
    q = [(0, src)]
    while q:
        d, v = heapq.heappop(q)
        if d != seen[v]:
            continue
        if all(x != y for x, y in zip(v, b)):
            return d
        for i, j in combinations(range(len(a)), 2):
            p = list(v)
            p[i], p[j] = p[j], p[i]
            p = tuple(p)
            if d + i + j < seen.get(p, math.inf):
                seen[p] = d + i + j
                heapq.heappush(q, (d + i + j, p))
    return -1


def splitting(t, message, limit, got):
    n = len(message)
    for b in range(1, n + 1):
        caps = [limit - len(f"<{j}/{b}>") for j in range(1, b + 1)]
        if min(caps) > 0 and sum(caps[:-1]) < n <= sum(caps):
            t.assertEqual(len(got), b)
            body = ""
            for i, x in enumerate(got, 1):
                suffix = f"<{i}/{b}>"
                t.assertTrue(x.endswith(suffix))
                if i < b:
                    t.assertEqual(len(x), limit)
                t.assertLessEqual(len(x), limit)
                t.assertGreater(len(x), len(suffix))
                body += x[: -len(suffix)]
            t.assertEqual(body, message)
            return
    t.assertEqual(got, [])


def check(t, n, fn, args, expected, public):
    a, *rest = args
    if n in (2408, 2424):
        out = design(t, n, fn, *args)
        if public:
            t.assertEqual(out, expected)
        return
    if n in (2415, 2458, 2471, 2476):
        root = tree(a)
        relationships = [(v, v.left, v.right) for v in nodes(root)]
        got = fn(root, *rest)
        if n == 2415:
            t.assertIs(got, root)
            t.assertEqual([(v, v.left, v.right) for v in nodes(got)], relationships)
            got = serialize(got)
        if n == 2458:
            t.assertEqual(serialize(root), a)
    elif n == 2487:
        head, original = linked(a)
        out = collect(fn(head))
        t.assertEqual(
            out, [node for i, node in enumerate(original) if a[i] == max(a[i:])]
        )
        got = [node.val for node in out]
    else:
        got = fn(*deepcopy(args))
    if n == 2468:
        splitting(t, *args, got)
        if public:
            t.assertEqual(got, expected)
        return

    def verify(want):
        if n == 2456:
            t.assertCountEqual(got, want)
        elif n == 2469:
            t.assertEqual(len(got), 2)
            for x, y in zip(got, want):
                t.assertAlmostEqual(x, y)
        else:
            t.assertEqual(got, want, args)

    if public:
        verify(expected)
        return
    if n == 2401:
        want = max(
            len(seq)
            for seq in segments(a)
            if all(x & y == 0 for x, y in combinations(seq, 2))
        )
    elif n == 2402:
        usage = [0] * a
        busy = [0] * a
        for i, j in sorted(rest[0]):
            r = min(range(a), key=lambda x: (max(busy[x], i), x))
            usage[r] += 1
            busy[r] = max(busy[r], i) + j - i
        want = max(range(a), key=lambda x: usage[x])
    elif n == 2404:
        want = min(
            (x for x in a if x % 2 == 0), key=lambda x: (-a.count(x), x), default=-1
        )
    elif n == 2405:
        want = len(a)
        for s in subsets(range(1, len(a))):
            p = (0,) + s + (len(a),)
            if all(len(set(a[i:j])) == j - i for i, j in zip(p, p[1:])):
                want = min(want, len(s) + 1)
    elif n == 2406:
        want = max(sum(x <= i <= y for x, y in a) for i in chain.from_iterable(a))
    elif n == 2407:
        want = max(
            len(p)
            for p in subsets(a)
            if all(0 < y - x <= rest[0] for x, y in zip(p, p[1:]))
        )
    elif n == 2409:
        days = [date.fromisoformat("2019-" + s).timetuple().tm_yday for s in args]
        want = len(set(range(days[0], days[1] + 1)) & set(range(days[2], days[3] + 1)))
    elif n == 2410:

        @lru_cache(None)
        def solve(i, remaining):
            if i == len(a):
                return 0
            return max(
                [solve(i + 1, remaining)]
                + [
                    1 + solve(i + 1, remaining[:j] + remaining[j + 1 :])
                    for j, x in enumerate(remaining)
                    if x >= a[i]
                ]
            )

        want = solve(0, tuple(rest[0]))
    elif n == 2411:
        want = []
        for i in range(len(a)):
            vals = [reduce(or_, a[i:j]) for j in range(i + 1, len(a) + 1)]
            want.append(vals.index(max(vals)) + 1)
    elif n == 2412:

        def need(p):
            cash = top = 0
            for cost, gain in p:
                top = max(top, cost - cash)
                cash += gain - cost
            return top

        want = max(need(p) for p in permutations(a))
    elif n == 2413:
        want = math.lcm(2, a)
    elif n == 2414:
        want = max(len(q) for q in segments(a) if q in string.ascii_lowercase)
    elif n == 2415:
        want = a.copy()
        for i in range(1, len(a).bit_length(), 2):
            l = (1 << i) - 1
            r = (2 << i) - 1
            want[l:r] = a[l:r][::-1]
    elif n == 2416:
        want = [
            sum(w.startswith(v[:i]) for w in a for i in range(1, len(v) + 1)) for v in a
        ]
    elif n == 2418:
        want = [a[rest[0].index(h)] for h in sorted(rest[0], reverse=True)]
    elif n == 2419:
        want = max((reduce(and_, s), len(s)) for s in segments(a))[1]
    elif n == 2420:
        k = rest[0]
        want = [
            i
            for i in range(k, len(a) - k)
            if a[i - k : i] == sorted(a[i - k : i], reverse=True)
            and a[i + 1 : i + k + 1] == sorted(a[i + 1 : i + k + 1])
        ]
    elif n == 2421:
        want = len(a)
        for x in set(a):
            for comp in parts(
                len(a), [(i, j) for i, j in rest[0] if a[i] <= x and a[j] <= x]
            ):
                want += math.comb(sum(a[i] == x for i in comp), 2)
    elif n == 2423:
        want = any(
            len(set(Counter(a[:i] + a[i + 1 :]).values())) == 1 for i in range(len(a))
        )
    elif n == 2425:
        want = reduce(xor, (x ^ y for x in a for y in rest[0]))
    elif n == 2426:
        b, d = rest
        want = sum(
            a[i] - a[j] <= b[i] - b[j] + d for i, j in combinations(range(len(a)), 2)
        )
    elif n == 2427:
        want = sum(a % x == rest[0] % x == 0 for x in range(1, min(args) + 1))
    elif n == 2428:
        want = max(
            sum(a[i + u][j + v] for u in range(3) for v in range(3) if u != 1 or v == 1)
            for i in range(len(a) - 2)
            for j in range(len(a[0]) - 2)
        )
    elif n == 2429:
        want = min(
            (x for x in range(1, 256) if x.bit_count() == rest[0].bit_count()),
            key=lambda x: x ^ a,
        )
    elif n == 2430:

        @lru_cache(None)
        def cuts(s):
            return max(
                [1]
                + [
                    1 + cuts(s[i:])
                    for i in range(1, len(s) // 2 + 1)
                    if s[:i] == s[i : 2 * i]
                ]
            )

        want = cuts(a)
    elif n == 2432:
        ends = [0] + [q[1] for q in rest[0]]
        want = min((ends[i] - ends[i + 1], x) for i, (x, y) in enumerate(rest[0]))[1]
    elif n == 2433:
        t.assertEqual(list(accumulate(got, xor)), a)
        return
    elif n == 2434:

        @lru_cache(None)
        def printout(w, st):
            if not w:
                return st[::-1]
            push = printout(w[1:], st + w[0])
            return min(push, st[-1] + printout(w, st[:-1])) if st else push

        want = printout(a, "")
    elif n == 2435:

        def count(i, j, d):
            d += a[i][j]
            if i + 1 == len(a) and j + 1 == len(a[0]):
                return d % rest[0] == 0
            return (count(i + 1, j, d) if i + 1 < len(a) else 0) + (
                count(i, j + 1, d) if j + 1 < len(a[0]) else 0
            )

        want = count(0, 0, 0)
    elif n == 2437:
        want = sum(
            all(c == "?" or x == c for c, x in zip(a, f"{i:02}:{j:02}"))
            for i in range(24)
            for j in range(60)
        )
    elif n == 2438:
        v = [1 << i for i in range(32) if a >> i & 1]
        want = [math.prod(v[x : y + 1]) % 1000000007 for x, y in rest[0]]
    elif n == 2439:

        def feasible(x):
            v = a[:]
            for i in range(len(v) - 1, 0, -1):
                v[i - 1] += max(0, v[i] - x)
            return v[0] <= x

        want = next(x for x in range(max(a) + 1) if feasible(x))
    elif n == 2440:
        want = max(
            len(a) - 1 - len(p)
            for p in subsets(rest[0])
            if len({sum(a[i] for i in q) for q in parts(len(a), p)}) == 1
        )
    elif n == 2441:
        want = max((x for x in a if -x in a and x > 0), default=-1)
    elif n == 2442:
        want = len(set(a + [int("".join(reversed(str(x)))) for x in a]))
    elif n == 2443:
        want = any(i + int(str(i)[::-1]) == a for i in range(a + 1))
    elif n == 2444:
        want = sum(min(x) == rest[0] and max(x) == rest[1] for x in segments(a))
    elif n == 2446:

        def times(v):
            x, y = [int(t[:2]) * 60 + int(t[3:]) for t in v]
            return set(range(x, y + 1))

        want = bool(times(a) & times(rest[0]))
    elif n in (2447, 2470):
        want = sum(
            (math.gcd if n == 2447 else math.lcm)(*p) == rest[0] for p in segments(a)
        )
    elif n == 2448:
        want = min(
            sum(abs(i - x) * v for x, v in zip(a, rest[0]))
            for i in range(min(a), max(a) + 1)
        )
    elif n == 2449:
        want = min(
            sum(abs(x - y) for x, y in zip(a, p)) // 4
            for p in permutations(rest[0])
            if all(x % 2 == y % 2 for x, y in zip(a, p))
        )
    elif n == 2451:
        sig = [[ord(x) - ord(y) for x, y in zip(w, w[1:])] for w in a]
        want = next(w for w, d in zip(a, sig) if sig.count(d) == 1)
    elif n == 2452:
        want = [
            w for w in a if min(sum(x != y for x, y in zip(w, v)) for v in rest[0]) <= 2
        ]
    elif n == 2453:
        want = min(
            a, key=lambda x: (-sum(y >= x and (y - x) % rest[0] == 0 for y in a), x)
        )
    elif n == 2454:
        want = [
            ([y for y in a[i + 1 :] if y > x] + [-1, -1])[1] for i, x in enumerate(a)
        ]
    elif n == 2455:
        x = [v for v in a if not v % 3 and v % 2 == 0]
        want = sum(x) // max(1, len(x))
    elif n == 2456:
        ids, views = rest
        records = lambda c: [i for i, v in enumerate(a) if v == c]
        totals = {c: sum(views[i] for i in records(c)) for c in a}
        want = [
            [c, ids[min(records(c), key=lambda i: (-views[i], ids[i]))]]
            for c in totals
            if totals[c] == max(totals.values())
        ]
    elif n == 2457:
        want = next(i for i in range(10001) if sum(map(int, str(a + i))) <= rest[0])
    elif n == 2458:

        def height(root, x):
            if root is None or root.val == x:
                return -1
            return 1 + max(height(root.left, x), height(root.right, x))

        want = [height(tree(a), x) for x in rest[0]]
    elif n == 2460:
        v = a[:]
        for i in range(1, len(v)):
            if v[i] == v[i - 1]:
                v[i - 1] *= 2
                v[i] = 0
        want = [x for x in v if x] + [0] * v.count(0)
    elif n == 2461:
        want = max(
            (sum(p) for p in segments(a) if len(p) == len(set(p)) == rest[0]), default=0
        )
    elif n == 2462:
        v = list(enumerate(a))
        k, c = rest
        want = 0
        for _ in range(k):
            p = min(v[:c] + v[-c:], key=lambda p: p[::-1])
            want += p[1]
            v.remove(p)
    elif n == 2463:
        factory = rest[0]
        want = min(
            sum(abs(x - factory[j][0]) for x, j in zip(a, p))
            for p in product(range(len(factory)), repeat=len(a))
            if all(p.count(j) <= cap for j, (v, cap) in enumerate(factory))
        )
    elif n == 2465:
        pool = a[:]
        values = set()
        while pool:
            x, y = min(pool), max(pool)
            values.add((x + y) / 2)
            pool.remove(x)
            pool.remove(y)
        want = len(values)
    elif n == 2466:
        hi, z, o = rest

        def count(i):
            if i > hi:
                return 0
            return int(i >= a) + count(i + z) + count(i + o)

        want = count(0)
    elif n == 2467:
        bob, amount = rest
        adj = [[] for _ in amount]
        for x, y in a:
            adj[x].append(y)
            adj[y].append(x)
        paths = [[0]]
        leaves = []
        for p in paths:
            u = p[-1]
            if u == bob:
                route = p[::-1]
            children = [x for x in adj[u] if x not in p]
            if not children:
                leaves.append(p)
            for v in children:
                paths.append(p + [v])

        def score(p):
            opened = set()
            s = 0
            for i, x in enumerate(p):
                y = route[i] if i < len(route) else None
                if x not in opened:
                    s += amount[x] // (2 if x == y else 1)
                opened.update((x, y))
            return s

        want = max(map(score, leaves))
    elif n == 2469:
        want = [a + 273.15, 9 * a / 5 + 32]
    elif n == 2471:
        want = 0
        for j in range(len(a).bit_length()):
            v = a[2**j - 1 : 2 ** (j + 1) - 1]
            for i, x in enumerate(sorted(v)):
                u = v.index(x)
                if i != u:
                    v[u], v[i] = v[i], v[u]
                    want += 1
    elif n == 2472:

        @lru_cache(None)
        def pal(i):
            if i >= len(a):
                return 0
            return max(
                [pal(i + 1)]
                + [
                    1 + pal(j)
                    for j in range(i + rest[0], len(a) + 1)
                    if a[i:j] == a[i:j][::-1]
                ]
            )

        want = pal(0)
    elif n == 2475:
        want = sum(len(set(p)) == 3 for p in combinations(a, 3))
    elif n == 2476:
        v = [x for x in a if x is not None]
        want = [
            [
                max((x for x in v if x <= y), default=-1),
                min((x for x in v if x >= y), default=-1),
            ]
            for y in rest[0]
        ]
    elif n == 2477:
        want = 0
        for edge in a:
            v = next(
                p for p in parts(len(a) + 1, [e for e in a if e != edge]) if 0 not in p
            )
            want += math.ceil(len(v) / rest[0])
    elif n == 2478:
        k, length = rest
        want = 0
        for cuts in combinations(range(1, len(a)), k - 1):
            p = (0,) + cuts + (len(a),)
            want += all(
                y - x >= length and a[x] in "2357" and a[y - 1] not in "2357"
                for x, y in zip(p, p[1:])
            )
    elif n == 2481:

        def cover(left):
            if not left:
                return 0
            k = min(left)
            return 1 + cover(left - {k, (k + a // 2) % a} if a % 2 == 0 else left - {k})

        want = 0 if a == 1 else cover(set(range(a)))
    elif n == 2482:
        want = [
            [
                row.count(1) + col.count(1) - row.count(0) - col.count(0)
                for col in zip(*a)
            ]
            for row in a
        ]
    elif n == 2483:
        want = min(range(len(a) + 1), key=lambda i: a[:i].count("N") + a[i:].count("Y"))
    elif n == 2484:
        want = sum(q == q[::-1] for q in combinations(a, 5))
    elif n == 2485:
        want = next(
            (i for i in range(1, a + 1) if sum(range(i + 1)) == sum(range(i, a + 1))),
            -1,
        )
    elif n == 2486:
        target = rest[0]
        want = len(target) - max(
            len(q) for q in subsets(a) if target.startswith("".join(q))
        )
    elif n == 2487:
        want = [x for i, x in enumerate(a) if not any(y > x for y in a[i + 1 :])]
    elif n == 2488:
        want = sum(sorted(p)[(len(p) - 1) // 2] == rest[0] for p in segments(a))
    elif n == 2490:
        v = a.split()
        want = all(x[-1] == y[0] for x, y in zip(v, v[1:] + v[:1]))
    elif n == 2491:

        def pair(items, goal=None):
            if not items:
                return 0
            for j in range(1, len(items)):
                v = items[0] + items[j]
                if goal is None or goal == v:
                    w = pair(items[1:j] + items[j + 1 :], v)
                    if w >= 0:
                        return w + items[0] * items[j]
            return -1

        want = pair(a)
    elif n == 2492:
        dist = [math.inf] * (a + 1)
        edges = rest[0]
        for x, y, c in edges:
            if x == 1:
                dist[y] = min(dist[y], c)
            if y == 1:
                dist[x] = min(dist[x], c)
        for _ in range(2 * a + 2):
            for u, v, c in edges:
                for x, y in ((u, v), (v, u)):
                    if dist[x] < math.inf:
                        dist[y] = min(dist[y], dist[x], c)
        want = dist[a]
    elif n == 2493:
        edges = [(x - 1, y - 1) for x, y in rest[0]]
        d = [[0 if i == j else 1000 for i in range(a)] for j in range(a)]
        for i, j in edges:
            d[i][j] = d[j][i] = 1
        for k, i, j in product(range(a), repeat=3):
            d[i][j] = min(d[i][j], d[i][k] + d[k][j])
        valid = any(
            all(c[i] != c[j] for i, j in edges) for c in product((0, 1), repeat=a)
        )
        want = (
            sum(
                max(d[x][y] for x in comp for y in comp) + 1 for comp in parts(a, edges)
            )
            if valid
            else -1
        )
    elif n == 2496:
        want = max(
            len(x) if any(c in string.ascii_lowercase for c in x) else int(x) for x in a
        )
    elif n == 2497:
        es, k = rest
        want = max(
            x + sum(a[j] for j in group)
            for i, x in enumerate(a)
            for group in subsets([u + v - i for u, v in es if i in (u, v)])
            if len(group) <= k
        )
    elif n == 2498:

        def jump(path):
            q = [0] + list(path) + [0]
            return max(abs(x - y) for x, y in zip(q, q[1:]))

        want = min(jump(p) for p in permutations(a[1:]))
    elif n == 2499:
        want = swap_cost(*args)
    elif n == 2500:
        v = deepcopy(a)
        want = 0
        while v[0]:
            vals = list(map(max, v))
            want += max(vals)
            for row, x in zip(v, vals):
                row.remove(x)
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

        def time(i):
            return f"{i // 60:02}:{i % 60:02}"

        def edges(n, base=0):
            order = r.sample(range(base, base + n), n)
            return [[order[i], order[ri(0, i - 1)]] for i in range(1, n)]

        if n == 2401:
            yield [nums(size, 1, 255)]
        elif n == 2402:
            starts = r.sample(range(0, 40), size)
            yield [m, [[i, i + ri(1, 20)] for i in starts]]
        elif n == 2404:
            yield [nums(size, 0, 10)]
        elif n in (2405, 2423, 2430, 2434, 2484):
            yield [word(size, "abc" if n != 2484 else "012")]
        elif n == 2406:
            yield [[sorted(nums(2, 1, 20)) for _ in a]]
        elif n in (2407, 2453, 2461):
            yield [a, ri(1, size)]
        elif n == 2408:
            ops = ["SQL"]
            ps = [[["x", "y"], [1, 2]]]
            for i in range(40):
                op = r.choice(["ins", "ins", "sel", "exp", "rmv"])
                name = r.choice("xxyyz")
                param = [name]
                if op == "ins":
                    param.append([word(m) for _ in range(ri(1, 3))])
                if op in ("rmv", "sel"):
                    param.append(ri(1, 6))
                if op == "sel":
                    param.append(ri(1, 4))
                ops.append(op)
                ps.append(param)
            yield [ops, ps]
        elif n == 2409:
            yield [
                (date(2019, 1, 1) + timedelta(days=z)).strftime("%m-%d")
                for _ in range(2)
                for z in sorted(nums(2, 0, 364))
            ]
        elif n == 2410:
            yield [a[:5], nums(h)]
        elif n in (2411, 2433, 2454, 2460):
            yield [nums(size, 0, 5)]
        elif n == 2412:
            yield [[nums(2, 0, 8) for x in a[:6]]]
        elif n in (2413, 2481, 2485):
            yield [ri(1, 100)]
        elif n == 2414:
            yield [word(size, "abcdefxyz")]
        elif n == 2415:
            yield [nums(2 ** ri(1, 4) - 1)]
        elif n == 2416:
            yield [[word(ri(1, 8), "aab") for _ in a]]
        elif n == 2418:
            yield [[word(3) for _ in a], r.sample(range(1, 100), size)]
        elif n in (2419, 2475):
            yield [nums(size, 1, 4)]
        elif n == 2420:
            yield [a, ri(1, size // 2)]
        elif n == 2421:
            yield [nums(size, 1, 4), edges(size)]
        elif n == 2424:
            ops = ["LUPrefix"]
            args = [[size]]
            for i in r.sample(range(1, size + 1), size):
                ops.extend(["longest", "upload", "longest"])
                args.extend([[], [i], []])
            yield [ops, args]
        elif n == 2425:
            yield [a, nums(m)]
        elif n == 2426:
            yield [nums(size, -5, 5), nums(size, -5, 5), ri(-5, 5)]
        elif n in (2427, 2429):
            yield nums(2, 1, 255)
        elif n == 2428:
            yield [[nums(m + 2, 0, 10) for _ in range(h + 2)]]
        elif n == 2432:
            ids = [0]
            for _ in a:
                ids.append(r.choice([j for j in range(size) if j != ids[-1]]))
            yield [size, [list(p) for p in zip(ids, accumulate(a))]]
        elif n == 2435:
            yield [[nums(h, 0, 4) for i in range(m)], ri(1, 9)]
        elif n == 2437:
            yield [
                "".join(c if c == ":" or ri(0, 1) else "?" for c in time(ri(0, 1439)))
            ]
        elif n == 2438:
            x = ri(1, 10**9)
            yield [x, [sorted(nums(2, 0, x.bit_count() - 1)) for _ in a]]
        elif n == 2439:
            yield [nums(size, 0, 9)]
        elif n == 2440:
            yield [nums(size, 1, 5), edges(size)]
        elif n == 2441:
            yield [[v * r.choice([-1, 1]) for v in a]]
        elif n == 2442:
            yield [nums(size, 1, 200)]
        elif n == 2443:
            yield [ri(0, 1200)]
        elif n == 2444:
            yield [a, *sorted(nums(2))]
        elif n == 2446:
            yield [[time(j) for j in sorted(nums(2, 0, 1439))] for _ in range(2)]
        elif n in (2447, 2470):
            yield [a, ri(1, 18)]
        elif n == 2448:
            yield [a, nums(size, 1, 10)]
        elif n == 2449:
            v = nums(m, 3, 15)
            b = v[:]
            if m >= 2:
                i, j = r.sample(range(m), 2)
                b[i] -= 2
                b[j] += 2
            r.shuffle(b)
            yield [v, b]
        elif n == 2451:
            s = nums(h + 1, 0, 5)
            words = ["".join(chr(97 + z + i) for z in s) for i in range(size - 1)]
            words.append(words[0][:-1] + "z")
            r.shuffle(words)
            yield [words]
        elif n == 2452:
            yield [[word(h) for _ in a], [word(h) for _ in range(m)]]
        elif n == 2455:
            yield [a]
        elif n == 2456:
            yield [list(word(size)), [word(2) for _ in a], nums(size, 0, 4)]
        elif n == 2457:
            yield [ri(1, 9999), ri(1, 25)]
        elif n == 2458:
            v = r.sample(range(1, size + 1), size)
            yield [v, r.sample(v[1:], ri(1, size - 1))]
        elif n == 2462:
            yield [a, ri(1, size), ri(1, size)]
        elif n == 2463:
            caps = nums(h, 0, m)
            caps[ri(0, h - 1)] = m
            yield [
                r.sample(range(-20, 20), m),
                [list(x) for x in zip(r.sample(range(-20, 20), h), caps)],
            ]
        elif n == 2465:
            yield [nums(2 * m, 0, 12)]
        elif n == 2466:
            yield [m, m + h, ri(1, m), ri(1, m)]
        elif n == 2467:
            yield [edges(size), ri(1, size - 1), [2 * x for x in nums(size, -7, 7)]]
        elif n == 2468:
            yield [word(ri(1, 55), "a bc"), ri(3, 15)]
        elif n == 2469:
            yield [ri(0, 100000) / 100]
        elif n == 2471:
            yield [r.sample(range(1, 100), size)]
        elif n == 2472:
            yield [word(size, "aab"), ri(1, size)]
        elif n == 2476:
            yield [random_bst(r, size), nums(m, 1, 215)]
        elif n == 2477:
            yield [edges(size), m]
        elif n == 2478:
            yield [word(size, "123456789"), ri(1, size), ri(1, size)]
        elif n in (2482, 2500):
            yield [[nums(h, 0, 1) if n == 2482 else nums(h) for i in range(m)]]
        elif n == 2483:
            yield [word(size, "YN")]
        elif n == 2486:
            yield [word(size), word(h)]
        elif n == 2487:
            yield [a]
        elif n == 2488:
            yield [r.sample(range(1, size + 1), size), ri(1, size)]
        elif n == 2490:
            yield [" ".join(word(ri(1, 5), "abX") for _ in range(m))]
        elif n == 2491:
            yield [nums(2 * m, 1, 6)]
        elif n == 2492:
            yield [size, [p + [ri(1, 20)] for p in edges(size, 1)]]
        elif n == 2493:
            possible = list(combinations(range(1, size + 1), 2))
            yield [size, list(map(list, r.sample(possible, ri(1, len(possible)))))]
        elif n == 2496:
            yield [[word(ri(1, 8), "0123456ab") for _ in a]]
        elif n == 2497:
            yield [
                nums(size, -10, 10),
                [list(p) for p in combinations(range(size), 2) if ri(0, 1)],
                ri(0, size - 1),
            ]
        elif n == 2498:
            yield [[0] + sorted(r.sample(range(1, 50), m + 1))]
        elif n == 2499:
            k = ri(1, 6)
            yield [nums(k, 1, k), nums(k, 1, k)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        2401,
        2402,
        2404,
        2405,
        2406,
        2407,
        2408,
        2409,
        2410,
        2411,
        2412,
        2413,
        2414,
        2415,
        2416,
        2418,
        2419,
        2420,
        2421,
        2423,
        2424,
        2425,
        2426,
        2427,
        2428,
        2429,
        2430,
        2432,
        2433,
        2434,
        2435,
        2437,
        2438,
        2439,
        2440,
        2441,
        2442,
        2443,
        2444,
        2446,
        2447,
        2448,
        2449,
        2451,
        2452,
        2453,
        2454,
        2455,
        2456,
        2457,
        2458,
        2460,
        2461,
        2462,
        2463,
        2465,
        2466,
        2467,
        2468,
        2469,
        2470,
        2471,
        2472,
        2475,
        2476,
        2477,
        2478,
        2481,
        2482,
        2483,
        2484,
        2485,
        2486,
        2487,
        2488,
        2490,
        2491,
        2492,
        2493,
        2496,
        2497,
        2498,
        2499,
        2500,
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
