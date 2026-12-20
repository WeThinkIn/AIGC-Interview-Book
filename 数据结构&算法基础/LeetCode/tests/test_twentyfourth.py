"""CN samples and independent small-case oracles, twentyfourth group."""

import sys, unittest, random, math, string
from copy import deepcopy
from itertools import combinations, permutations, product
from pathlib import Path
from functools import lru_cache, reduce

from local_batch import Batch
from test_hot100 import tree, TreeNode, ListNode, linked
from test_tenth import segments

BATCH = Batch("twentyfourth", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from operator import xor


def design(t, n, fn, ops, ps):
    obj = fn(*deepcopy(ps[0]))
    out = [None]
    if n == 2336:
        pool = set(range(1, 1100))
    if n == 2349:
        store = {}
    if n == 2353:
        foods, kinds, scores = ps[0]
        rating = dict(zip(foods, scores))
    for op, p in zip(ops[1:], ps[1:], strict=True):
        got = getattr(obj, op)(*p)
        want = None
        if n == 2336:
            if op == "popSmallest":
                want = min(pool)
                pool.remove(want)
            else:
                pool.add(p[0])
        if n == 2349:
            if op == "change":
                store[p[0]] = p[1]
            else:
                want = min((i for i, x in store.items() if x == p[0]), default=-1)
        if n == 2353:
            if op == "changeRating":
                rating[p[0]] = p[1]
            else:
                want = min(
                    (x for x, y in zip(foods, kinds) if y == p[0]),
                    key=lambda x: (-rating[x], x),
                )
        t.assertEqual(got, want, (op, p))
        out.append(got)
    return out


def components(n, es):
    g = [set() for _ in range(n)]
    for x, y in es:
        g[x].add(y)
        g[y].add(x)
    pool = set(range(n))
    while pool:
        q = [pool.pop()]
        for x in q:
            q.extend(g[x] & pool)
            pool -= g[x]
        yield q


def reach(edges, x):
    order = []
    while x >= 0 and x not in order:
        order.append(x)
        x = edges[x]
    return order, (len(order) - order.index(x) if x != -1 else -1)


def boards(a, k):
    @lru_cache(None)
    def part(i, p):
        if i == len(a):
            return 0
        x = a[i]
        return (
            min(
                j - 1 + part(i + 1, last)
                for j in range(1, x + 1)
                for last in range(p, x + 1)
                if (
                    j == 1
                    and x == last
                    or j > 1
                    and p * (j - 1) <= x - last <= last * (j - 1)
                )
            )
            if p <= min(a[i:])
            else 100000
        )

    return part(0, k)


def moves(s, t):
    q = [s]
    for w in q:
        if w == t:
            return True
        for i in range(len(w) - 1):
            if w[i : i + 2] in ("_L", "R_"):
                v = w[:i] + w[i : i + 2][::-1] + w[i + 2 :]
                if v not in q:
                    q.append(v)
    return False


def changes(a):
    @lru_cache(None)
    def visit(state):
        if not any(state):
            return 0
        return 1 + min(
            visit(tuple(x - (i in ids) for i, x in enumerate(state)))
            for ids in subsets([i for i, x in enumerate(state) if x])
            if 1 <= len(ids) <= 2
        )

    return visit(tuple(a))


def check(t, n, fn, args, expected, public):
    a, *rest = args
    if n in (2336, 2349, 2353):
        out = design(t, n, fn, *args)
        if public:
            t.assertEqual(out, expected)
        return
    if n == 2326:
        got = fn(a, rest[0], linked(rest[1])[0])
    elif n == 2385:
        got = fn(tree(a), rest[0])
    else:
        got = fn(*deepcopy(args))
    if n == 2334:
        lengths = {len(s) for s in segments(a) if min(s) * len(s) > rest[0]}
        t.assertIn(got, lengths or {-1})
        return
    if public:
        if n == 2303:
            t.assertAlmostEqual(got, expected)
        else:
            t.assertEqual(got, expected)
        return
    if n == 2301:
        sub, rules = rest
        want = any(
            all(x == y or [x, y] in rules for x, y in zip(sub, s))
            for s in segments(a)
            if len(s) == len(sub)
        )
    elif n == 2302:
        want = sum(sum(s) * len(s) < rest[0] for s in segments(a))
    elif n == 2303:
        want = (
            sum(next(rate for x, rate in a if x >= y) for y in range(1, rest[0] + 1))
            / 100
        )
    elif n == 2304:
        cost = rest[0]

        def price(p):
            return sum(a[i][j] for i, j in enumerate(p)) + sum(
                cost[a[i][j]][p[i + 1]] for i, j in enumerate(p[:-1])
            )

        want = min(price(p) for p in product(range(len(a[0])), repeat=len(a)))
    elif n == 2305:
        k = rest[0]

        def peak(p):
            v = [0] * k
            for x, i in zip(a, p):
                v[i] += x
            return max(v)

        want = min(map(peak, product(range(k), repeat=len(a))))
    elif n == 2306:
        want = sum(
            x[0] + y[1:] not in a and y[0] + x[1:] not in a
            for x, y in permutations(a, 2)
        )
    elif n == 2310:
        dp = [0]
        for v in range(1, a + 1):
            dp.append(
                1
                + min(
                    (dp[v - i] for i in range(1, v + 1) if i % 10 == rest[0]),
                    default=10**6,
                )
            )
        want = dp[a] if dp[a] < 10**6 else -1
    elif n == 2311:
        want = max(len(s) for s in subsets(a) if int("".join(s) or "0", 2) <= rest[0])
    elif n == 2312:
        w, prices = rest

        @lru_cache(None)
        def sell(x, y):
            return max(
                [0]
                + [v for p, q, v in prices if (x, y) == (p, q)]
                + [sell(i, y) + sell(x - i, y) for i in range(1, x)]
                + [sell(x, j) + sell(x, y - j) for j in range(1, y)]
            )

        want = sell(a, w)
    elif n == 2315:
        want = sum(s.count("*") for s in a.split("|")[::2])
    elif n == 2316:
        want = math.comb(a, 2) - sum(
            math.comb(len(q), 2) for q in components(a, rest[0])
        )
    elif n == 2317:
        possible = {0}
        for x in a:
            possible = {v ^ (x & (x ^ z)) for v in possible for z in range(32)}
        want = max(possible)
    elif n == 2318:
        want = sum(
            all(math.gcd(x, y) == 1 and x != y for x, y in zip(p, p[1:]))
            and all(x != y for x, y in zip(p, p[2:]))
            for p in product(range(1, 7), repeat=a)
        )
    elif n == 2319:
        real = {(i, j) for i, row in enumerate(a) for j, x in enumerate(row) if x}
        want = real == {(i, j) for i in range(len(a)) for j in (i, len(a) - 1 - i)}
    elif n == 2320:
        want = sum("11" not in "".join(p) for p in product("01", repeat=a)) ** 2
    elif n == 2321:
        b = rest[0]
        want = max(
            max(sum(a[:i] + b[i:j] + a[j:]), sum(b[:i] + a[i:j] + b[j:]))
            for i in range(len(a) + 1)
            for j in range(i, len(a) + 1)
        )
    elif n == 2322:

        def score(edges):
            values = [
                reduce(xor, (a[i] for i in comp)) for comp in components(len(a), edges)
            ]
            return max(values) - min(values)

        want = min(map(score, combinations(rest[0], len(a) - 3)))
    elif n == 2325:
        letters = sorted(string.ascii_lowercase, key=a.index)
        want = "".join(" " if c == " " else chr(97 + letters.index(c)) for c in rest[0])
    elif n == 2326:
        width, vals = rest
        want = [[-1] * width for _ in range(a)]
        coords = [[(i, j) for j in range(width)] for i in range(a)]
        order = []
        while coords:
            order.extend(coords.pop(0))
            coords = list(zip(*coords))[::-1]
        for (x, y), v in zip(order, vals):
            want[x][y] = v
    elif n == 2327:
        delay, forget = rest
        people = [1]
        for day in range(2, a + 1):
            people = [x for x in people if day - x < forget]
            people += [day] * sum(day - x >= delay for x in people)
        want = len(people)
    elif n == 2328:

        def count(i, j):
            return 1 + sum(
                count(x, y)
                for x, y in [(i + u, j + v) for u, v in DIRS]
                if 0 <= x < len(a) and 0 <= y < len(a[0]) and a[x][y] > a[i][j]
            )

        want = sum(count(i, j) for i in range(len(a)) for j in range(len(a[0])))
    elif n == 2332:
        passengers, cap = rest

        def rides(t0):
            q = sorted(passengers + [t0])
            for bus in sorted(a):
                for _ in range(cap):
                    if q and q[0] <= bus:
                        if q.pop(0) == t0:
                            return True
            return False

        want = max(x for x in range(1, max(a) + 1) if x not in passengers and rides(x))
    elif n == 2333:
        b, k1, k2 = rest

        @lru_cache(None)
        def cost(i, k):
            if i == len(a):
                return 0
            delta = abs(a[i] - b[i])
            return min(
                (delta - x) ** 2 + cost(i + 1, k - x) for x in range(min(delta, k) + 1)
            )

        want = cost(0, k1 + k2)
    elif n == 2335:
        want = changes(a)
    elif n == 2337:
        want = moves(*args)
    elif n == 2338:
        m = rest[0]
        ways = [1] * m
        for _ in range(1, a):
            ways = [
                sum(v for j, v in enumerate(ways, 1) if x % j == 0)
                for x in range(1, m + 1)
            ]
        want = sum(ways) % 1000000007
    elif n == 2341:
        q = a[:]
        pairs = 0
        while q:
            x = q.pop()
            if x in q:
                q.remove(x)
                pairs += 1
        want = [pairs, len(a) - 2 * pairs]
    elif n == 2342:
        want = max(
            (
                x + y
                for x, y in combinations(a, 2)
                if sum(map(int, str(x))) == sum(map(int, str(y)))
            ),
            default=-1,
        )
    elif n == 2343:
        want = [
            sorted((int(x[-w:]), i) for i, x in enumerate(a))[k - 1][1]
            for k, w in rest[0]
        ]
    elif n == 2344:
        want = next(
            (i for i, x in enumerate(sorted(a)) if all(v % x == 0 for v in rest[0])), -1
        )
    elif n == 2347:
        if all(x == rest[0][0] for x in rest[0]):
            want = "Flush"
        elif any(a.count(x) >= 3 for x in a):
            want = "Three of a Kind"
        elif len(set(a)) < 5:
            want = "Pair"
        else:
            want = "High Card"
    elif n == 2348:
        want = sum(not any(p) for p in segments(a))
    elif n == 2350:
        want = next(
            i
            for i in range(1, len(a) + 2)
            if len(set(combinations(a, i))) < rest[0] ** i
        )
    elif n == 2351:
        want = next(x for i, x in enumerate(a) if x in a[:i])
    elif n == 2352:
        want = sum(x == list(y) for x in a for y in zip(*a))
    elif n == 2354:
        want = sum(
            bin(x & y).count("1") + bin(x | y).count("1") >= rest[0]
            for x, y in product(set(a), repeat=2)
        )
    elif n == 2357:
        want = 0
        while any(a):
            v = min(x for x in a if x > 0)
            a = [max(x - v, 0) for x in a]
            want += 1
    elif n == 2358:
        a = sorted(a)

        def groups(i, old, count):
            if i == len(a):
                return 0
            return max(
                (
                    1 + groups(j, sum(a[i:j]), j - i)
                    for j in range(i + count + 1, len(a) + 1)
                    if sum(a[i:j]) > old
                ),
                default=-100,
            )

        want = groups(0, 0, 0)
    elif n == 2359:
        x = reach(a, rest[0])[0]
        y = reach(a, rest[1])[0]
        want = min(
            set(x) & set(y), key=lambda p: (max(x.index(p), y.index(p)), p), default=-1
        )
    elif n == 2360:
        want = max(reach(a, i)[1] for i in range(len(a)))
    elif n == 2363:
        both = a + rest[0]
        want = [
            [x, sum(c for v, c in both if v == x)] for x in sorted({x for x, v in both})
        ]
    elif n == 2364:
        want = sum(j - i != a[j] - a[i] for i, j in combinations(range(len(a)), 2))
    elif n == 2365:
        days = []
        for x in a:
            while x in days[-rest[0] :]:
                days.append(None)
            days.append(x)
        want = len(days)
    elif n == 2366:
        want = boards(a, 1)
    elif n == 2367:
        want = sum(y - x == z - y == rest[0] for x, y, z in combinations(a, 3))
    elif n == 2368:
        edges, blocked = rest
        want = next(
            len(c)
            for c in components(
                a, [(x, y) for x, y in edges if x not in blocked and y not in blocked]
            )
            if 0 in c
        )
    elif n == 2369:

        def valid(x):
            if not x:
                return True
            return (
                len(x) >= 2
                and x[0] == x[1]
                and valid(x[2:])
                or len(x) >= 3
                and len(set([x[1] - x[0], x[2] - x[1]])) == 1
                and x[1] - x[0] in (0, 1)
                and valid(x[3:])
            )

        want = valid(a)
    elif n == 2370:
        want = max(
            len(x)
            for x in subsets(a)
            if all(abs(ord(u) - ord(v)) <= rest[0] for u, v in zip(x, x[1:]))
        )
    elif n == 2373:
        want = [
            [
                max(a[i + u][j + v] for u in range(3) for v in range(3))
                for j in range(len(a) - 2)
            ]
            for i in range(len(a) - 2)
        ]
    elif n == 2374:
        want = max(
            range(len(a)), key=lambda x: sum(j for j, v in enumerate(a) if v == x)
        )
    elif n == 2375:
        want = next(
            "".join(x)
            for x in permutations("123456789", len(a) + 1)
            if all((u < v) == (c == "I") for u, v, c in zip(x, x[1:], a))
        )
    elif n == 2376:
        want = sum(len(set(str(i))) == len(str(i)) for i in range(1, a + 1))
    elif n == 2379:
        want = min(x.count("W") for x in segments(a) if len(x) == rest[0])
    elif n == 2380:
        want = 0
        while "01" in a:
            a = a.replace("01", "10")
            want += 1
    elif n == 2381:
        chars = list(a)
        abc = string.ascii_lowercase
        for i, j, d in rest[0]:
            for p in range(i, j + 1):
                chars[p] = abc[(abc.index(chars[p]) + (1 if d else -1)) % 26]
        want = "".join(chars)
    elif n == 2382:
        want = []
        for i in rest[0]:
            a[i] = 0
            want.append(max((sum(s) for s in segments(a) if all(s)), default=0))
    elif n == 2383:
        exp, loss, gains = rest

        def win(e, x):
            for u, v in zip(loss, gains):
                if e <= u or x <= v:
                    return False
                e -= u
                x += v
            return True

        want = next(
            z
            for z in range(sum(loss) + max(gains) + 3)
            if any(win(a + i, exp + z - i) for i in range(z + 1))
        )
    elif n == 2384:
        want = str(
            max(
                int("".join(p))
                for i in range(1, len(a) + 1)
                for p in permutations(a, i)
                if p == p[::-1] and (p[0] != "0" or len(p) == 1)
            )
        )
    elif n == 2385:
        active = {rest[0]}
        want = 0
        pairs = [(a[(i - 1) // 2], a[i]) for i in range(1, len(a))]
        while len(active) < len(a):
            active = active | {x for edge in pairs if set(edge) & active for x in edge}
            want += 1
    elif n == 2386:
        want = sorted(map(sum, subsets(a)), reverse=True)[rest[0] - 1]
    elif n == 2389:
        ss = list(subsets(a))
        want = [max(len(x) for x in ss if sum(x) <= q) for q in rest[0]]
    elif n == 2390:
        while "*" in a:
            i = a.index("*")
            a = a[: i - 1] + a[i + 1 :]
        want = a
    elif n == 2391:
        want = sum(len(s) for s in a)
        for c in "MPG":
            last = max((i for i, x in enumerate(a) if c in x), default=0)
            want += sum(rest[0][:last])
    elif n == 2395:
        want = any(
            a[i] + a[i + 1] == a[j] + a[j + 1]
            for i, j in combinations(range(len(a) - 1), 2)
        )
    elif n == 2396:

        def pal(x, k):
            s = []
            while x:
                x, d = divmod(x, k)
                s.append(d)
            return s == s[::-1]

        want = all(pal(a, k) for k in range(2, a - 1))
    elif n == 2397:
        want = max(
            sum(all(j in cols or not x for j, x in enumerate(row)) for row in a)
            for cols in combinations(range(len(a[0])), rest[0])
        )
    elif n == 2398:
        costs, budget = rest
        want = max(
            (
                j - i
                for i, j in combinations(range(len(a) + 1), 2)
                if max(a[i:j]) + (j - i) * sum(costs[i:j]) <= budget
            ),
            default=0,
        )
    elif n == 2399:
        want = all(a.rindex(c) - a.index(c) - 1 == rest[0][ord(c) - 97] for c in set(a))
    elif n == 2400:
        want = sum(a + sum(p) == rest[0] for p in product((-1, 1), repeat=rest[1]))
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
        if n == 2301:
            yield [
                word(size, "aAbB1"),
                word(ri(1, size), "aAbB1"),
                [list(x) for x in r.sample(list(permutations("aAbB1", 2)), size)],
            ]
        elif n == 2302:
            yield [a, ri(1, 300)]
        elif n == 2303:
            tops = sorted(r.sample(range(1, 100), m))
            yield [[[x, ri(0, 100)] for x in tops], ri(0, tops[-1])]
        elif n == 2304:
            rows, cols = ri(2, 4), ri(2, 4)
            values = r.sample(range(rows * cols), rows * cols)
            yield [
                [values[i : i + cols] for i in range(0, len(values), cols)],
                [nums(cols, 1, 100) for i in values],
            ]
        elif n == 2305:
            v = a[:6]
            yield [v, ri(2, 4)]
        elif n == 2306:
            yield [
                r.sample(
                    [x + y for x in "abcdef" for y in ("", "a", "ba", "abc")], size
                )
            ]
        elif n == 2310:
            yield [ri(0, 120), ri(0, 9)]
        elif n == 2311:
            yield [word(size, "01"), ri(1, 90)]
        elif n == 2312:
            combos = list(product(range(1, m + 1), range(1, h + 1)))
            yield [
                m,
                h,
                [[x, y, ri(1, 30)] for x, y in r.sample(combos, ri(1, len(combos)))],
            ]
        elif n == 2315:
            yield ["|".join(word(ri(0, 7), "*a**b") for _ in range(2 * m + 1)) or "a"]
        elif n == 2316:
            yield [
                size,
                [list(x) for x in combinations(range(size), 2) if ri(0, 3) == 0],
            ]
        elif n == 2317:
            yield [nums(size, 0, 15)]
        elif n == 2318:
            yield [ri(1, 5)]
        elif n == 2319:
            k = m + 2
            g = [
                [ri(1, 6) if i == j or i + j == k - 1 else 0 for j in range(k)]
                for i in range(k)
            ]
            if ri(0, 1):
                g[ri(0, k - 1)][ri(0, k - 1)] = ri(0, 3)
            yield [g]
        elif n == 2320:
            yield [size]
        elif n == 2321:
            yield [a, nums(size)]
        elif n in (2322, 2368):
            order = r.sample(range(size), size)
            edges = [[order[i], order[ri(0, i - 1)]] for i in range(1, size)]
            r.shuffle(edges)
            yield (
                [a, edges]
                if n == 2322
                else [size, edges, r.sample(range(1, size), ri(1, size - 1))]
            )
        elif n == 2325:
            yield [
                word(size, "abc ") + "".join(r.sample(string.ascii_lowercase, 26)),
                word(20, "abcxye "),
            ]
        elif n == 2326:
            yield [m, h, nums(ri(1, m * h))]
        elif n == 2327:
            k = ri(2, size)
            yield [size, ri(1, k - 1), k]
        elif n == 2328:
            yield [[nums(h, 1, 8) for _ in range(m)]]
        elif n == 2332:
            yield [r.sample(range(2, 25), m), r.sample(range(2, 25), size), ri(1, 5)]
        elif n == 2333:
            yield [a, nums(size), ri(0, 9), ri(0, 9)]
        elif n == 2334:
            yield [a, ri(1, 40)]
        elif n == 2335:
            yield [nums(3, 0, 5)]
        elif n in (2336, 2349, 2353):
            ops = [
                {
                    2336: "SmallestInfiniteSet",
                    2349: "NumberContainers",
                    2353: "FoodRatings",
                }[n]
            ]
            foods = list("abcdefghijk"[:size])
            kinds = list(word(size, "abc"))
            args = [[foods, kinds, nums(size, 1, 5)] if n == 2353 else []]
            for _ in range(45):
                if n == 2336:
                    op = r.choice(["popSmallest", "addBack"])
                    p = [ri(1, 15)] if op == "addBack" else []
                elif n == 2349:
                    op = r.choice(["change", "find"])
                    p = [ri(1, 8), ri(1, 4)] if op == "change" else [ri(1, 4)]
                else:
                    op = r.choice(["changeRating", "highestRated"])
                    p = (
                        [r.choice(foods), ri(1, 4)]
                        if op == "changeRating"
                        else [r.choice(kinds)]
                    )
                ops.append(op)
                args.append(p)
            yield [ops, args]
        elif n == 2337:
            v = word(size, "LR___")
            target = v
            for _ in a:
                i = ri(0, size - 2)
                if target[i : i + 2] in ("_L", "R_"):
                    target = target[:i] + target[i : i + 2][::-1] + target[i + 2 :]
            yield [v, r.choice([target, word(size, "LR___")])]
        elif n == 2338:
            yield [size, ri(1, 20)]
        elif n == 2341:
            yield [nums(size, 0, 6)]
        elif n == 2342:
            yield [nums(size, 1, 100000)]
        elif n == 2343:
            yield [
                [word(m, "00123123") for _ in a],
                [[ri(1, size), ri(1, m)] for x in a],
            ]
        elif n == 2344:
            yield [a, nums(m)]
        elif n == 2347:
            cards = r.sample(list(product(range(1, 14), "abcd")), 5)
            yield list(map(list, zip(*cards)))
        elif n == 2348:
            yield [[r.choice([-1, 0, 0, 0, 1]) for _ in a]]
        elif n == 2350:
            yield [nums(size, 1, m), m]
        elif n == 2351:
            yield [word(size)]
        elif n == 2352:
            yield [[nums(m, 1, 3) for _ in range(m)]]
        elif n == 2354:
            yield [a, ri(1, 10)]
        elif n == 2357:
            yield [nums(size, 0, 5)]
        elif n == 2358:
            yield [a]
        elif n in (2359, 2360, 2374):
            edges = [
                r.choice([j for j in range(0 if n == 2374 else -1, size) if j != i])
                for i in range(size)
            ]
            yield [edges] + (nums(2, 0, size - 1) if n == 2359 else [])
        elif n == 2363:
            yield [
                [[x, ri(1, 50)] for x in r.sample(range(1, 12), m)] for _ in range(2)
            ]
        elif n == 2364:
            yield [a]
        elif n == 2365:
            yield [nums(size, 1, 4), ri(1, size)]
        elif n == 2366:
            yield [nums(size, 1, 8)]
        elif n == 2367:
            yield [sorted(r.sample(range(21), size)), ri(1, 7)]
        elif n == 2369:
            yield [nums(size, 1, 3)]
        elif n == 2370:
            yield [word(size, "abcefxyz"), ri(0, 25)]
        elif n == 2373:
            yield [[nums(size) for _ in a]]
        elif n == 2375:
            yield [word(ri(1, 4), "ID")]
        elif n == 2376:
            yield [ri(1, 5000)]
        elif n == 2379:
            yield [word(size, "WB"), ri(1, size)]
        elif n == 2380:
            yield [word(size, "01")]
        elif n == 2381:
            yield [
                word(size, "abcdxyz"),
                [sorted(nums(2, 0, size - 1)) + [ri(0, 1)] for x in a],
            ]
        elif n == 2382:
            yield [a, r.sample(range(size), size)]
        elif n == 2383:
            yield [ri(1, 20), ri(1, 10), a, nums(size)]
        elif n == 2384:
            yield [word(ri(1, 6), "001123")]
        elif n == 2385:
            v = r.sample(range(1, 100), size)
            yield [v, r.choice(v)]
        elif n == 2386:
            yield [nums(size, -8, 8), ri(1, 2**size)]
        elif n == 2389:
            yield [a, nums(m, 1, 60)]
        elif n == 2390:
            x = word(size)
            for i in range(ri(0, size)):
                x += "*" + word(ri(0, 1))
            yield [x]
        elif n == 2391:
            yield [[word(ri(1, 8), "MPG") for x in a], nums(size - 1)]
        elif n == 2395:
            yield [nums(size, -3, 6)]
        elif n == 2396:
            yield [ri(4, 300)]
        elif n == 2397:
            yield [[nums(h, 0, 1) for i in range(m)], ri(1, h)]
        elif n == 2398:
            yield [a, nums(size), ri(1, 300)]
        elif n == 2399:
            x = list("abcdefgh"[:m] * 2)
            r.shuffle(x)
            x = "".join(x)
            d = [max(0, x.rfind(c) - x.find(c) - 1) for c in string.ascii_lowercase]
            if ri(0, 1):
                d[ri(0, m - 1)] += 1
            yield [x, d]
        elif n == 2400:
            yield [ri(1, 15), ri(1, 15), ri(1, 10)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        2301,
        2302,
        2303,
        2304,
        2305,
        2306,
        2310,
        2311,
        2312,
        2315,
        2316,
        2317,
        2318,
        2319,
        2320,
        2321,
        2322,
        2325,
        2326,
        2327,
        2328,
        2332,
        2333,
        2334,
        2335,
        2336,
        2337,
        2338,
        2341,
        2342,
        2343,
        2344,
        2347,
        2348,
        2349,
        2350,
        2351,
        2352,
        2353,
        2354,
        2357,
        2358,
        2359,
        2360,
        2363,
        2364,
        2365,
        2366,
        2367,
        2368,
        2369,
        2370,
        2373,
        2374,
        2375,
        2376,
        2379,
        2380,
        2381,
        2382,
        2383,
        2384,
        2385,
        2386,
        2389,
        2390,
        2391,
        2395,
        2396,
        2397,
        2398,
        2399,
        2400,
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
