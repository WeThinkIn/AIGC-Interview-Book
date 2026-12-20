"""CN samples and independent small-case oracles, twentysixth group."""

import sys, unittest, random, math, heapq, string
from collections import Counter
from copy import deepcopy
from itertools import (
    combinations,
    permutations,
    product,
    accumulate,
    chain,
    combinations_with_replacement,
)
from pathlib import Path
from functools import lru_cache, reduce

from local_batch import Batch
from test_hot100 import tree, TreeNode, ListNode
from test_tenth import segments, blocks

BATCH = Batch("twentysixth", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from operator import or_, xor


def parts(a):
    for cuts in subsets(range(1, len(a))):
        yield [a[i:j] for i, j in zip((0,) + cuts, cuts + (len(a),))]


def all_roots(n, edges, price=None):
    g = [[] for _ in range(n)]
    for a, b in edges:
        g[a].append(b)
        g[b].append(a)
    for root in range(n):
        q = [(root, -1, 0)]
        for u, p, s in q:
            for v in g[u]:
                if v != p:
                    q.append((v, u, s + (price[v] if price else 0)))
        yield q


def reachable(limit):
    seen = {(1, 1)}
    q = [(1, 1)]
    for x, y in q:
        for a, b in ((x - y, y), (x, y - x), (2 * x, y), (x, 2 * y)):
            if 0 < a <= limit and 0 < b <= limit and (a, b) not in seen:
                seen.add((a, b))
                q.append((a, b))
    return seen


def can_convert(s, t):
    seen = {s}
    q = [s]
    for x in q:
        if x == t:
            return True
        for i, j in permutations(range(len(s)), 2):
            z = list(x)
            z[i] = max(x[i], x[j])
            z[j] = str(int(x[i] != x[j]))
            y = "".join(z)
            if y not in seen:
                seen.add(y)
                q.append(y)
    return False


def gridcut(a):
    m, h = len(a), len(a[0])
    for block in [None] + [
        (i, j) for i in range(m) for j in range(h) if 0 < i + j < m + h - 2
    ]:
        q = [(0, 0)]
        for i, j in q:
            for x, y in ((i + 1, j), (i, j + 1)):
                if x < m and y < h and a[x][y] and (x, y) != block and (x, y) not in q:
                    q.append((x, y))
        if (m - 1, h - 1) not in q:
            return True
    return False


def baskets(a, b):
    start = tuple(sorted(a)), tuple(sorted(b))
    q = [(0, start)]
    dist = {start: 0}
    while q:
        d, key = heapq.heappop(q)
        if d != dist[key]:
            continue
        a, b = key
        if a == b:
            return d
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if x == y:
                    continue
                state = (
                    tuple(sorted(a[:i] + (y,) + a[i + 1 :])),
                    tuple(sorted(b[:j] + (x,) + b[j + 1 :])),
                )
                nd = d + min(x, y)
                if nd < dist.get(state, math.inf):
                    dist[state] = nd
                    heapq.heappush(q, (nd, state))
    return -1


def gridtime(a):
    m, h = len(a), len(a[0])
    cells = {(0, 0)}
    for time in range(1, max(map(max, a)) + m + h + 3):
        cells = {
            (i + di, j + dj)
            for i, j in cells
            for di, dj in DIRS
            if 0 <= i + di < m and 0 <= j + dj < h and a[i + di][j + dj] <= time
        }
        if (m - 1, h - 1) in cells:
            return time
        if not cells:
            return -1
    return -1


def pairable(a):
    @lru_cache(None)
    def dp(s):
        if len(s) < 2:
            return 0
        return max(
            [dp(s[1:])]
            + [
                2 + dp(s[1:i] + s[i + 1 :])
                for i, y in enumerate(s)
                if i and 2 * s[0] <= y
            ]
        )

    return dp(tuple(sorted(a)))


def prime(v):
    return v >= 2 and all(v % d for d in range(2, math.isqrt(v) + 1))


def choose_two(d, e, a, b):
    for end in range(a + b, 2 * (a + b) + 1):
        for first in combinations([v for v in range(1, end + 1) if v % d], a):
            if sum(v not in first and v % e != 0 for v in range(1, end + 1)) >= b:
                return end


def power(a, r, k):
    return max(
        min(
            sum(a[max(0, i - r) : i + r + 1]) + sum(abs(z - i) <= r for z in p)
            for i in range(len(a))
        )
        for p in combinations_with_replacement(range(len(a)), k)
    )


def make_lcp(s):
    return [
        [
            next(
                (z for z, (x, y) in enumerate(zip(s[i:], s[j:])) if x != y),
                len(s) - max(i, j),
            )
            for j in range(len(s))
        ]
        for i in range(len(s))
    ]


def design(t, n, fn, ops, ps):
    instance = fn(*ps[0])
    out = [None]
    if n == 2502:
        mem = [0] * ps[0][0]
    else:
        x, k = ps[0]
        seq = []
    for op, p in zip(ops[1:], ps[1:], strict=True):
        if op == "allocate":
            size, mid = p
            want = next(
                (i for i in range(len(mem) - size + 1) if not any(mem[i : i + size])),
                -1,
            )
            if want >= 0:
                mem[want : want + size] = [mid] * size
        elif op == "freeMemory":
            want = mem.count(p[0])
            mem = [0 if v == p[0] else v for v in mem]
        elif op == "consec":
            seq.append(p[0])
            want = seq[-k:] == [x] * k
        else:
            raise AssertionError(op)
        got = getattr(instance, op)(*p)
        t.assertEqual(got, want, (op, p))
        out.append(got)
    return out


@lru_cache(None)
def bitsteps(limit):
    dist = {0: 0}
    q = [0]
    for x in q:
        for i in range(limit.bit_length()):
            for y in (x - (1 << i), x + (1 << i)):
                if y not in dist and 0 <= y <= limit:
                    dist[y] = dist[x] + 1
                    q.append(y)
    return dist


@lru_cache(None)
def coordset():
    return reachable(96)


def check(t, n, fn, args, expected, public):
    a, *rest = args
    if n in (2502, 2526):
        out = design(t, n, fn, *args)
        if public:
            t.assertEqual(out, expected)
        return
    if n == 2583:
        got = fn(tree(a), *rest)
    else:
        got = fn(*deepcopy(args))
    if public:
        t.assertIsNotNone(expected)
        t.assertEqual(got, expected, args)
        return
    if n == 2501:
        want = max(
            (
                len(p)
                for p in subsets(sorted(a))
                if len(p) > 1 and all(x * x == y for x, y in zip(p, p[1:]))
            ),
            default=-1,
        )
    elif n == 2503:
        want = []
        for v in rest[0]:
            groups = blocks(
                (i, j) for i, row in enumerate(a) for j, x in enumerate(row) if x < v
            )
            want.append(next((len(g) for g in groups if (0, 0) in g), 0))
    elif n == 2506:
        want = sum(set(x) == set(y) for x, y in combinations(a, 2))
    elif n == 2507:
        while True:
            y = a
            z = 0
            for d in range(2, a + 1):
                while y % d == 0:
                    y //= d
                    z += d
            if z == a:
                break
            a = z
        want = a
    elif n == 2508:
        es = set(map(tuple, rest[0]))
        opts = set(combinations(range(1, a + 1), 2)) - es
        want = any(
            all(
                v % 2 == 0
                for v in Counter(chain.from_iterable(es | set(extra))).values()
            )
            for tsize in range(3)
            for extra in combinations(opts, tsize)
        )
    elif n == 2509:
        want = []
        for x, y in rest[0]:
            path = []
            while x:
                path.append(x)
                x //= 2
            s = 0
            while y not in path:
                s += 1
                y //= 2
            want.append(1 + s + path.index(y))
    elif n == 2511:
        want = max(
            (
                len(p) - 2
                for p in segments(a)
                if len(p) >= 2 and p[0] * p[-1] == -1 and not any(p[1:-1])
            ),
            default=0,
        )
    elif n == 2512:
        neg, reports, ids, k = rest
        want = [
            x
            for _, x in sorted(
                (sum(-3 if w in a else int(w in neg) for w in msg.split()), x)
                for msg, x in zip(reports, ids)
            )[:k]
        ]
    elif n == 2513:
        want = choose_two(*args)
    elif n == 2514:
        want = math.prod(len(set(permutations(w))) for w in a.split()) % 1000000007
    elif n == 2515:
        w, i = rest
        want = next(
            (
                d
                for d in range(len(a))
                if a[(i + d) % len(a)] == w or a[(i - d) % len(a)] == w
            ),
            -1,
        )
    elif n == 2516:
        want = min(
            (
                i + len(a) - j
                for i in range(len(a) + 1)
                for j in range(i, len(a) + 1)
                if all((a[:i] + a[j:]).count(x) >= rest[0] for x in "abc")
            ),
            default=-1,
        )
    elif n == 2517:
        want = max(
            min(abs(x - y) for x, y in combinations(p, 2))
            for p in combinations(a, rest[0])
        )
    elif n == 2518:
        want = sum(rest[0] <= sum(p) <= sum(a) - rest[0] for p in subsets(a))
    elif n == 2520:
        want = sum(a % int(c) == 0 for c in str(a))
    elif n == 2521:
        want = sum(prime(d) and math.prod(a) % d == 0 for d in range(2, max(a) + 1))
    elif n == 2522:
        want = min(
            (len(p) for p in parts(a) if max(map(int, p)) <= rest[0]), default=-1
        )
    elif n == 2523:
        p = [v for v in range(a, rest[0] + 1) if prime(v)]
        want = list(
            min(combinations(p, 2), key=lambda z: z[1] - z[0], default=(-1, -1))
        )
    elif n == 2525:
        bulky = any(x >= 10000 for x in args[:3]) or math.prod(args[:3]) >= 10**9
        want = (("Neither", "Heavy"), ("Bulky", "Both"))[bulky][args[3] >= 100]
    elif n == 2527:
        want = reduce(xor, ((x | y) & z for x, y, z in product(a, repeat=3)))
    elif n == 2528:
        want = power(*args)
    elif n == 2529:
        want = max(sum(x < 0 for x in a), sum(x > 0 for x in a))
    elif n == 2530:

        @lru_cache(None)
        def pick(v, k):
            if not k:
                return 0
            return max(
                x + pick(v[:i] + ((x + 2) // 3,) + v[i + 1 :], k - 1)
                for i, x in enumerate(v)
            )

        want = pick(tuple(a), rest[0])
    elif n == 2531:
        b = rest[0]
        want = any(
            len(set(a[:i] + y + a[i + 1 :])) == len(set(b[:j] + x + b[j + 1 :]))
            for i, x in enumerate(a)
            for j, y in enumerate(b)
        )

    elif n == 2535:
        want = abs(sum(a) - sum(int(c) for x in a for c in str(x)))
    elif n == 2536:
        want = [
            [
                sum(x <= i <= u and y <= j <= v for x, y, u, v in rest[0])
                for j in range(a)
            ]
            for i in range(a)
        ]
    elif n == 2537:
        want = sum(
            sum(x == y for x, y in combinations(p, 2)) >= rest[0] for p in segments(a)
        )
    elif n == 2538:
        want = max(s for q in all_roots(*args) for x, y, s in q)
    elif n == 2540:
        want = min(set(a) & set(rest[0]), default=-1)
    elif n == 2541:
        b, k = rest
        if a == b:
            want = 0
        elif not k or sum(a) != sum(b) or any((x - y) % k for x, y in zip(a, b)):
            want = -1
        else:
            want = sum(abs(x - y) for x, y in zip(a, b)) // (2 * k)
    elif n == 2542:
        want = max(
            sum(x for x, y in p) * min(y for x, y in p)
            for p in combinations(zip(a, rest[0]), rest[1])
        )
    elif n == 2543:
        want = tuple(args) in coordset()
    elif n == 2544:
        want = sum(int(d) * (-1) ** i for i, d in enumerate(str(a)))
    elif n == 2545:
        want = sorted(a, key=lambda row: -row[rest[0]])
    elif n == 2546:
        want = can_convert(*args)
    elif n == 2547:
        want = min(
            sum(rest[0] + sum(b.count(x) > 1 for x in b) for b in p) for p in parts(a)
        )
    elif n == 2549:
        allowed = {a}
        while True:
            s = allowed | {
                i for i in range(1, a + 1) if any(x % i == 1 for x in allowed)
            }
            if s == allowed:
                break
            allowed = s
        want = len(s)
    elif n == 2550:
        want = 0
        for dirs in product((1, -1), repeat=a):
            dest = [(i + d) % a for i, d in enumerate(dirs)]
            want += len(set(dest)) < a or any(dest[dest[i]] == i for i in range(a))
    elif n == 2551:
        vals = [sum(b[0] + b[-1] for b in p) for p in parts(a) if len(p) == rest[0]]
        want = max(vals) - min(vals)
    elif n == 2552:
        want = sum(i < k < j < l for i, j, k, l in combinations(a, 4))
    elif n == 2553:
        want = list(map(int, "".join(map(str, a))))
    elif n == 2554:
        want = max(
            len(p)
            for p in subsets(set(range(1, rest[0] + 1)) - set(a))
            if sum(p) <= rest[1]
        )
    elif n == 2555:
        want = max(
            sum(x <= z <= x + rest[0] or y <= z <= y + rest[0] for z in a)
            for x, y in product(a, repeat=2)
        )
    elif n == 2556:
        want = gridcut(a)
    elif n == 2558:
        for _ in range(rest[0]):
            a[a.index(max(a))] = int(max(a) ** 0.5)
        want = sum(a)
    elif n in (2559, 2586):

        def vowels(l, r):
            return sum(set(w[0] + w[-1]) <= set("aeiou") for w in a[l : r + 1])

        want = [vowels(*p) for p in rest[0]] if n == 2559 else vowels(*rest)
    elif n == 2560:
        want = min(
            max(a[i] for i in p)
            for p in combinations(range(len(a)), rest[0])
            if all(y - x > 1 for x, y in zip(p, p[1:]))
        )
    elif n == 2561:
        want = baskets(*args)
    elif n == 2562:
        want = sum(
            int(str(a[i]) + str(a[-i - 1])) if i != len(a) - i - 1 else a[i]
            for i in range((len(a) + 1) // 2)
        )
    elif n == 2563:
        want = sum(rest[0] <= x + y <= rest[1] for x, y in combinations(a, 2))
    elif n == 2564:
        want = []
        for x, y in rest[0]:
            z = bin(x ^ y)[2:]
            i = a.find(z)
            want.append([i, i + len(z) - 1] if i >= 0 else [-1, -1])
    elif n == 2565:
        b = rest[0]

        def sub(w):
            it = iter(a)
            return all(c in it for c in w)

        want = min(
            j - i
            for i in range(len(b) + 1)
            for j in range(i, len(b) + 1)
            if sub(b[:i] + b[j:])
        )
    elif n == 2566:
        vals = [int(str(a).replace(x, y)) for x in set(str(a)) for y in string.digits]
        want = max(vals) - min(vals)
    elif n == 2567:
        want = min(max(p) - min(p) for p in combinations(a, len(a) - 2))
    elif n == 2568:
        poss = {reduce(or_, p, 0) for p in subsets(a)}
        want = next(x for x in range(1, len(poss) + 1) if x not in poss)
    elif n == 2569:
        b, qs = rest
        want = []
        for op, x, y in qs:
            if op == 1:
                for i in range(x, y + 1):
                    a[i] = 1 - a[i]
            elif op == 2:
                b = [v + x * z for z, v in zip(a, b)]
            else:
                want.append(sum(b))
    elif n == 2570:
        rows = a + rest[0]
        want = [
            [key, sum(v for k, v in rows if k == key)]
            for key in sorted(set(k for k, v in rows))
        ]
    elif n == 2571:
        want = bitsteps(1024)[a]
    elif n == 2572:
        want = sum(
            all(
                math.prod(p) % (d * d) != 0
                for d in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
            )
            for p in subsets(a)
            if p
        )
    elif n == 2573:
        want = next(
            (
                "".join(w)
                for w in product(string.ascii_lowercase[: len(a)], repeat=len(a))
                if make_lcp(w) == a
            ),
            "",
        )
    elif n == 2574:
        want = [abs(sum(a[:i]) - sum(a[i + 1 :])) for i in range(len(a))]
    elif n == 2575:
        want = [int(int(a[: i + 1]) % rest[0] == 0) for i in range(len(a))]
    elif n == 2576:
        want = pairable(a)
    elif n == 2577:
        want = gridtime(a)
    elif n == 2578:
        want = min(
            int(p[:i]) + int(p[i:])
            for w in permutations(str(a))
            for p in ["".join(w)]
            for i in range(1, len(p))
        )
    elif n == 2579:
        cells = {(0, 0)}
        for _ in range(a - 1):
            cells |= {(i + x, j + y) for i, j in cells for x, y in DIRS}
        want = len(cells)
    elif n == 2580:
        want = sum(
            all(
                p[i] == p[j] or a[i][1] < a[j][0] or a[j][1] < a[i][0]
                for i, j in combinations(range(len(a)), 2)
            )
            for p in product((0, 1), repeat=len(a))
        )
    elif n == 2581:
        want = sum(
            sum([y, x] in rest[0] for x, y, _ in q) >= rest[1]
            for q in all_roots(len(a) + 1, a)
        )
    elif n == 2582:
        want = 1
        d = 1
        for _ in range(rest[0]):
            want += d
            if want in (1, a):
                d = -d
    elif n == 2583:
        levels = Counter()

        def visit(u, depth):
            if u:
                levels[depth] += u.val
                visit(u.left, depth + 1)
                visit(u.right, depth + 1)

        visit(tree(a), 0)
        want = sorted(levels.values())[-rest[0]] if len(levels) >= rest[0] else -1
    elif n == 2584:
        want = next(
            (
                i
                for i in range(len(a) - 1)
                if math.gcd(math.prod(a[: i + 1]), math.prod(a[i + 1 :])) == 1
            ),
            -1,
        )
    elif n == 2585:
        want = sum(
            sum(v) == a
            for v in product(*(range(0, (c + 1) * mark, mark) for c, mark in rest[0]))
        )
    elif n == 2587:
        want = max(sum(x > 0 for x in accumulate(p)) for p in permutations(a))
    elif n == 2588:
        want = sum(
            all(
                sum((v >> i) & 1 for v in p) % 2 == 0
                for i in range(max(p).bit_length())
            )
            for p in segments(a)
        )
    elif n == 2589:
        want = next(
            len(p)
            for p in subsets(range(1, max(x[1] for x in a) + 1))
            if all(sum(l <= x <= r for x in p) >= d for l, r, d in a)
        )
    elif n == 2591:

        @lru_cache(None)
        def split(c, money):
            if not c:
                return 0 if not money else -100
            return max(
                (
                    int(x == 8) + split(c - 1, money - x)
                    for x in range(1, money + 1)
                    if x != 4
                ),
                default=-100,
            )

        want = max(-1, split(rest[0], a))
    elif n == 2592:
        want = max(sum(x < y for x, y in zip(a, p)) for p in permutations(a))
    elif n == 2593:
        left = set(range(len(a)))
        want = 0
        while left:
            i = min(left, key=lambda j: (a[j], j))
            want += a[i]
            left -= {i - 1, i, i + 1}
    elif n == 2594:
        want = sorted(v * c * c for v in a for c in range(1, rest[0] + 1))[rest[0] - 1]
    elif n == 2595:
        want = [bin(a)[2:][::-1][i::2].count("1") for i in (0, 1)]
    elif n == 2596:
        want = a[0][0] == 0
        for i, row in enumerate(a):
            for j, v in enumerate(row):
                if v:
                    want &= any(
                        a[x][y] == v - 1 and sorted((abs(i - x), abs(j - y))) == [1, 2]
                        for x, y in product(range(len(a)), repeat=2)
                    )
    elif n == 2597:
        want = sum(
            1
            for p in subsets(a)
            if p and all(abs(x - y) != rest[0] for x, y in combinations(p, 2))
        )
    elif n == 2598:
        free = list(a)
        want = 0
        while any((x - want) % rest[0] == 0 for x in free):
            free.remove(next(x for x in free if (x - want) % rest[0] == 0))
            want += 1
    elif n == 2600:
        want = max(
            map(sum, combinations([1] * a + [0] * rest[0] + [-1] * rest[1], rest[2]))
        )
    else:
        raise AssertionError(n)
    t.assertEqual(got, want, args)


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

        def rng():
            return sorted(nums(2, 0, size - 1))

        if n == 2501:
            yield [r.choices([2, 3, 4, 5, 9, 16, 25, 81, 256], k=size)]
        elif n == 2502:
            ops = ["Allocator"]
            ps = [[ri(1, 25)]]
            for _ in range(60):
                if ri(0, 2):
                    ops.append("allocate")
                    ps.append([ri(1, 10), ri(1, 5)])
                else:
                    ops.append("freeMemory")
                    ps.append([ri(1, 5)])
            yield [ops, ps]
        elif n == 2503:
            yield [[nums(h + 1) for _ in range(m + 1)], a]
        elif n == 2506:
            yield [[word(ri(1, 8), "abcd") for _ in a]]
        elif n == 2507:
            yield [ri(2, 500)]
        elif n == 2508:
            v = min(size, 7)
            edges = list(combinations(range(1, v + 1), 2))
            yield [v, r.sample(edges, ri(2, len(edges)))]
        elif n == 2509:
            yield [size, [r.sample(range(1, 1 << size), 2) for _ in a]]
        elif n == 2511:
            yield [nums(size, -1, 1)]
        elif n == 2512:
            yield [
                ["a", "b"],
                ["c", "d"],
                [" ".join(word(ri(1, 9), "abcde")) for _ in a],
                r.sample(range(1, 50), size),
                ri(1, size),
            ]
        elif n == 2513:
            yield [ri(2, 8), ri(2, 8), ri(1, 4), ri(1, 4)]
        elif n == 2514:
            yield [" ".join(word(ri(1, 6)) for _ in range(m))]
        elif n == 2515:
            yield [list(word(size)), word(1, "abcd"), ri(0, size - 1)]
        elif n == 2516:
            yield [word(size), ri(0, 3)]
        elif n == 2517:
            yield [a, ri(2, size)]
        elif n == 2518:
            yield [a, ri(1, 35)]
        elif n == 2520:
            yield [int(word(size, "123456789"))]
        elif n == 2521:
            yield [nums(size, 2, 50)]
        elif n == 2522:
            yield [word(size, "123456789"), ri(1, 1200) if m > 1 else h]
        elif n == 2523:
            l = ri(1, 200)
            yield [l, l + ri(0, 40)]
        elif n == 2525:
            yield [ri(1, 15000), ri(1, 1200), ri(1, 1200), ri(1, 210)]
        elif n == 2526:
            yield [
                ["DataStream"] + ["consec"] * 45,
                [[ri(1, 3), ri(1, 5)]] + [[x] for x in nums(45, 1, 3)],
            ]
        elif n == 2527:
            yield [a]
        elif n == 2528:
            yield [nums(m, 0, 6), ri(0, m - 1), ri(0, 5)]
        elif n == 2529:
            yield [sorted(nums(size, -6, 6))]
        elif n == 2530:
            yield [a[:5], ri(1, 5)]
        elif n == 2531:
            yield [word(size), word(m, "abcd")]
        elif n == 2535:
            yield [nums(size, 1, 2000)]
        elif n == 2536:
            qs = []
            for _ in range(size):
                i, u = rng()
                j, v = rng()
                qs.append([i, j, u, v])
            yield [size, qs]
        elif n == 2537:
            yield [nums(size, 1, 4), ri(1, 8)]
        elif n == 2538:
            yield [size, [[i, ri(0, i - 1)] for i in range(1, size)], a]
        elif n == 2540:
            yield [sorted(a), sorted(nums(m))]
        elif n == 2541:
            yield [a, r.sample(a, size) if m > 1 else nums(size), ri(0, 3)]
        elif n == 2542:
            yield [a, nums(size, 0, 7), ri(1, size)]
        elif n == 2543:
            yield [ri(1, 20), ri(1, 20)]
        elif n == 2544:
            yield [ri(1, 10**9)]
        elif n == 2545:
            items = r.sample(range(1, 100), m * h)
            yield [[items[i : i + h] for i in range(0, m * h, h)], ri(0, h - 1)]
        elif n == 2546:
            yield [word(m + 1, "01"), word(m + 1, "01")]
        elif n == 2547:
            yield [nums(size, 0, m % size), ri(1, 6)]
        elif n == 2549:
            yield [ri(1, 35)]
        elif n == 2550:
            yield [ri(3, 9)]
        elif n == 2551:
            yield [a, ri(1, size)]
        elif n == 2552:
            yield [r.sample(range(1, size + 1), size)]
        elif n == 2553:
            yield [nums(size, 1, 100000)]
        elif n == 2554:
            yield [a, size, ri(1, 25)]
        elif n == 2555:
            yield [sorted(a), ri(0, 7)]
        elif n == 2556:
            grid = [nums(h, 0, 1) for _ in range(m)]
            grid[-1][-1] = grid[0][0] = 1
            yield [grid]
        elif n == 2558:
            yield [nums(size, 1, 99999), ri(1, 35)]
        elif n in (2559, 2586):
            w = [word(ri(1, 6), "abcdeiu") for _ in a]
            yield [w, [rng() for _ in a]] if n == 2559 else [w, *rng()]
        elif n == 2560:
            yield [a, ri(1, (size + 1) // 2)]
        elif n == 2561:
            both = nums(m, 1, 9) * 2 if h > 1 else nums(2 * m, 1, 8)
            r.shuffle(both)
            yield [both[:m], both[m:]]
        elif n == 2562:
            yield [a]
        elif n == 2563:
            yield [nums(size, -12, 12), *sorted(nums(2, -15, 15))]
        elif n == 2564:
            yield [word(size, "01"), [nums(2, 0, 25) for _ in a]]
        elif n == 2565:
            yield [word(size), word(ri(1, 10))]
        elif n == 2566:
            yield [ri(1, 10**8)]
        elif n == 2567:
            yield [a]
        elif n == 2568:
            yield [nums(size, 1, 8)]
        elif n == 2569:
            qs = [
                r.choice([[1, *rng()], [2, ri(0, 12), 0], [3, 0, 0]]) for _ in range(40)
            ]
            yield [nums(size, 0, 1), a, qs + [[3, 0, 0]]]
        elif n == 2570:
            yield [
                [[x, ri(1, 15)] for x in sorted(set(nums(count)))]
                for count in (m, size)
            ]
        elif n == 2571:
            yield [ri(1, 480)]
        elif n == 2572:
            yield [nums(size, 1, 30)]
        elif n == 2573:
            k = min(4, m)
            mat = make_lcp(word(k))
            if h < 3:
                mat[ri(0, k - 1)][ri(0, k - 1)] = ri(0, k)
            yield [mat]
        elif n == 2574:
            yield [a]
        elif n == 2575:
            yield [word(size, string.digits), ri(1, 13)]
        elif n == 2576:
            yield [a]
        elif n == 2577:
            g = [nums(h + 1, 0, 15) for _ in range(m + 1)]
            g[0][0] = 0
            if size % 4:
                g[0][1] = 1
            yield [g]
        elif n == 2578:
            yield [ri(10, 99999)]
        elif n == 2579:
            yield [ri(1, 12)]
        elif n == 2580:
            yield [[sorted(nums(2, 0, 20)) for _ in a]]
        elif n == 2581:
            es = [[i, ri(0, i - 1)] for i in range(1, size)]
            opts = es + [e[::-1] for e in es]
            qs = r.sample(opts, ri(1, len(opts)))
            yield [es, qs, ri(0, len(qs))]
        elif n == 2582:
            yield [size, ri(1, 99)]
        elif n == 2583:
            yield [a, ri(1, size)]
        elif n == 2584:
            yield [nums(size, 1, 120)]
        elif n == 2585:
            yield [ri(1, 20), [nums(2, 1, 4) for _ in range(m)]]
        elif n == 2587:
            yield [nums(m + 1, -5, 5)]
        elif n == 2588:
            yield [nums(size, 0, 8)]
        elif n == 2589:
            tasks = []
            for _ in a:
                x, y = sorted(nums(2, 1, size))
                tasks.append([x, y, ri(1, y - x + 1)])
            yield [tasks]
        elif n == 2591:
            yield [ri(1, 50), ri(2, 7)]
        elif n == 2592:
            yield [nums(m + 1, 1, 4)]
        elif n == 2593:
            yield [nums(size, 1, 5)]
        elif n == 2594:
            yield [a, ri(1, 30)]
        elif n == 2595:
            yield [ri(1, 1000)]
        elif n == 2596:
            dim = m + 2
            seq = r.sample(range(dim * dim), dim * dim)
            if h > 2:
                idx = seq.index(0)
                seq[idx], seq[0] = seq[0], seq[idx]
            yield [[seq[i : i + dim] for i in range(0, dim * dim, dim)]]
        elif n == 2597:
            yield [a, ri(1, 7)]
        elif n == 2598:
            yield [nums(size, -10, 10), ri(1, size)]
        elif n == 2600:
            yield [m, h, 2, ri(0, m + h + 2)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        2501,
        2502,
        2503,
        2506,
        2507,
        2508,
        2509,
        2511,
        2512,
        2513,
        2514,
        2515,
        2516,
        2517,
        2518,
        2520,
        2521,
        2522,
        2523,
        2525,
        2526,
        2527,
        2528,
        2529,
        2530,
        2531,
        2535,
        2536,
        2537,
        2538,
        2540,
        2541,
        2542,
        2543,
        2544,
        2545,
        2546,
        2547,
        2549,
        2550,
        2551,
        2552,
        2553,
        2554,
        2555,
        2556,
        2558,
        2559,
        2560,
        2561,
        2562,
        2563,
        2564,
        2565,
        2566,
        2567,
        2568,
        2569,
        2570,
        2571,
        2572,
        2573,
        2574,
        2575,
        2576,
        2577,
        2578,
        2579,
        2580,
        2581,
        2582,
        2583,
        2584,
        2585,
        2586,
        2587,
        2588,
        2589,
        2591,
        2592,
        2593,
        2594,
        2595,
        2596,
        2597,
        2598,
        2600,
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
