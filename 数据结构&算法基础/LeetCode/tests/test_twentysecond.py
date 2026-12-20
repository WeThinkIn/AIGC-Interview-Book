"""CN samples and independent small-case oracles, twentysecond group."""

import sys, unittest, random, math, string
from copy import deepcopy
from itertools import combinations, permutations, product, groupby, accumulate, chain
from pathlib import Path
from functools import lru_cache

from local_batch import Batch
from test_hot100 import TreeNode, ListNode, linked, collect
from test_core import serialize
from test_tenth import segments

BATCH = Batch("twentysecond", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


def design(t, n, fn, ops, ps):
    obj = fn(*ps[0])
    out = [None]
    if n == 2102:
        cities = []
        rank = 0
    else:
        state = [0] * ps[0][0]
    for op, p in zip(ops[1:], ps[1:], strict=True):
        result = getattr(obj, op)(*p)
        want = None
        if n == 2102:
            if op == "add":
                cities.append((-p[1], p[0]))
            else:
                want = sorted(cities)[rank][1]
                rank += 1
        else:
            if op == "fix":
                state[p[0]] = 1
            elif op == "unfix":
                state[p[0]] = 0
            elif op == "flip":
                state = [1 - x for x in state]
            elif op == "all":
                want = all(state)
            elif op == "one":
                want = any(state)
            elif op == "count":
                want = sum(state)
            elif op == "toString":
                want = "".join(map(str, state))
            t.assertEqual(obj.count(), sum(state))
            t.assertEqual(obj.one(), any(state))
            t.assertEqual(obj.all(), all(state))
        t.assertEqual(result, want)
        out.append(result)
    return out


def balanced(s, locked):
    for options in product("()", repeat=locked.count("0")):
        opts = iter(options)
        v = 0
        for c, b in zip(s, locked):
            v += 1 if (c if b == "1" else next(opts)) == "(" else -1
            if v < 0:
                break
        if v == 0:
            return True
    return False


def check(t, n, fn, args, expected, public):
    a, *rest = args
    if n in (2102, 2166):
        got = design(t, n, fn, *args)
        if public:
            t.assertEqual(got, expected)
        return
    if n == 2130:
        head, orig = linked(a)
        got = fn(head)
        t.assertEqual(collect(head), orig)
        t.assertEqual([node.val for node in orig], a)
    elif n == 2181:
        head, orig = linked(a)
        result = collect(fn(head))
        t.assertTrue(set(result) <= set(orig))
        got = [node.val for node in result]
    elif n == 2196:
        root = fn(deepcopy(a))
        got = serialize(root)
        seen = set()
        edges = []
        q = [root]
        for node in q:
            t.assertNotIn(node.val, seen)
            seen.add(node.val)
            for side, child in [(1, node.left), (0, node.right)]:
                if child:
                    edges.append([node.val, child.val, side])
                    q.append(child)
        t.assertCountEqual(edges, a)
        if public:
            t.assertEqual(got, expected)
        return
    else:
        got = fn(*deepcopy(args))
    if n == 2122:
        t.assertEqual(len(got) * 2, len(a))
        t.assertTrue(all(type(x) == int and x > 0 for x in got))
        k = min(got) - min(a)
        t.assertGreater(k, 0)
        t.assertCountEqual(a, [x + d for x in got for d in [-k, k]])
        return

    def verify(want):
        if n in (2115, 2150, 2155):
            t.assertCountEqual(got, want)
        else:
            t.assertEqual(got, want, args)

    if public:
        verify(expected)
        return
    if n == 2101:

        def reach(i):
            q = [i]
            for j in q:
                x, y, r = a[j]
                for k, (u, v, _) in enumerate(a):
                    if k not in q and math.hypot(u - x, v - y) <= r:
                        q.append(k)
            return len(q)

        want = max(map(reach, range(len(a))))
    elif n == 2103:
        want = sum(
            len({x for x, y in zip(a[::2], a[1::2]) if y == d}) == 3
            for d in "0123456789"
        )
    elif n == 2104:
        want = sum(max(x) - min(x) for x in segments(a))
    elif n == 2105:

        def fill(side, cap):
            left = cap
            ans = 0
            for x in side:
                if left < x:
                    left = cap
                    ans += 1
                left -= x
            return ans, left

        h = len(a) // 2
        l, x = fill(a[:h], rest[0])
        r, y = fill(a[::-1][:h], rest[1])
        want = l + r + int(len(a) % 2 == 1 and max(x, y) < a[h])
    elif n == 2106:
        start, k = rest
        d = dict(a)
        want = 0
        for moves in product((-1, 1), repeat=k):
            seen = set(accumulate(moves, initial=start))
            want = max(want, sum(d.get(x, 0) for x in seen))
    elif n == 2108:
        want = next((x for x in a if x == x[::-1]), "")
    elif n == 2109:
        want = "".join((" " if i in rest[0] else "") + c for i, c in enumerate(a))
    elif n == 2110:
        want = sum(all(x - y == 1 for x, y in zip(s, s[1:])) for s in segments(a))
    elif n == 2111:
        k = rest[0]
        want = len(a) - sum(
            max(len(x) for x in subsets(a[i::k]) if list(x) == sorted(x))
            for i in range(k)
        )
    elif n == 2114:
        want = max(len(x.split()) for x in a)
    elif n == 2115:
        ing, stock = rest
        avail = set(stock)
        for _ in range(len(a)):
            for name, items in zip(a, ing):
                if set(items) <= avail:
                    avail.add(name)
        want = list(avail - set(stock))
    elif n == 2116:
        want = balanced(*args)
    elif n == 2117:
        raw = str(math.prod(range(a, rest[0] + 1)))
        trimmed = raw.rstrip("0")
        want = (
            (trimmed if len(trimmed) <= 10 else trimmed[:5] + "..." + trimmed[-5:])
            + "e"
            + str(len(raw) - len(trimmed))
        )
    elif n == 2119:
        want = int(str(int(str(a)[::-1]))[::-1]) == a
    elif n == 2120:
        pos, moves = rest
        want = []
        for i in range(len(moves)):
            x, y = pos
            count = 0
            for c in moves[i:]:
                x += (c == "D") - (c == "U")
                y += (c == "R") - (c == "L")
                if not (0 <= x < a and 0 <= y < a):
                    break
                count += 1
            want.append(count)
    elif n == 2121:
        want = [
            sum(abs(i - j) for j, y in enumerate(a) if x == y) for i, x in enumerate(a)
        ]
    elif n == 2124:
        want = list(a) == sorted(a)
    elif n == 2125:
        row = [s.count("1") for s in a]
        want = sum(
            row[i] * row[j]
            for i, j in combinations(range(len(a)), 2)
            if not any(row[i + 1 : j])
        )
    elif n == 2126:
        mass = a
        for x in sorted(rest[0]):
            if x > mass:
                break
            mass += x
        want = mass == a + sum(rest[0])
    elif n == 2127:

        def possible(order):
            return all(
                a[x] in (order[i - 1], order[(i + 1) % len(order)])
                for i, x in enumerate(order)
            )

        want = next(
            k
            for k in range(len(a), 1, -1)
            if any(
                possible(p) for p in permutations(range(len(a)), k) if p[0] == min(p)
            )
        )
    elif n == 2129:
        want = " ".join(
            w.lower() if len(w) <= 2 else w[0].upper() + w[1:].lower()
            for w in a.split()
        )
    elif n == 2130:
        want = max(x + y for x, y in zip(a, a[::-1]))
    elif n == 2131:
        want = 0
        for p in permutations(a):
            s = ""
            for x in p:
                s += x
                if s == s[::-1]:
                    want = max(want, len(s))
    elif n == 2132:
        h, w = rest
        empty = {(i, j) for i, r in enumerate(a) for j, x in enumerate(r) if not x}
        covered = set()
        for i, j in empty:
            q = {(i + x, j + y) for x in range(h) for y in range(w)}
            if q <= empty:
                covered.update(q)
        want = covered == empty
    elif n == 2133:
        want = all(sorted(r) == list(range(1, len(a) + 1)) for r in a + list(zip(*a)))
    elif n == 2134:
        want = min((a + a)[i : i + sum(a)].count(0) for i in range(len(a)))
    elif n == 2135:
        want = sum(
            any(set(s) < set(x) and len(x) == len(s) + 1 for s in a) for x in rest[0]
        )
    elif n == 2136:

        def finish(p):
            end = clock = 0
            for i in p:
                clock += a[i]
                end = max(end, clock + rest[0][i])
            return end

        want = min(map(finish, permutations(range(len(a)))))
    elif n == 2138:
        k, c = rest
        padded = a + c * (-len(a) % k)
        want = list(map("".join, zip(*[iter(padded)] * k)))
    elif n == 2139:
        q = [(1, rest[0], 0)]
        seen = set()
        for x, b, d in q:
            if x == a:
                want = d
                break
            if (x, b) in seen:
                continue
            seen.add((x, b))
            q.append((x + 1, b, d + 1))
            if b and x * 2 <= a:
                q.append((2 * x, b - 1, d + 1))
    elif n == 2140:
        want = max(
            sum(a[i][0] for i in p)
            for p in subsets(range(len(a)))
            if all(i + a[i][1] < j for i, j in zip(p, p[1:]))
        )
    elif n == 2141:
        energy = rest[0]
        want = max(
            s
            for s in range(sum(energy) // a + 1)
            if sum(min(x, s) for x in energy) >= s * a
        )
    elif n == 2144:

        @lru_cache(None)
        def pay(tup):
            if len(tup) < 3:
                return sum(tup)
            return min(
                sum(tup[i] for i in grp)
                - min(tup[i] for i in grp)
                + pay(tuple(x for i, x in enumerate(tup) if i not in grp))
                for grp in combinations(range(len(tup)), 3)
            )

        want = pay(tuple(a))
    elif n == 2145:
        lo, hi = rest
        want = sum(
            all(lo <= v <= hi for v in accumulate(a, initial=x))
            for x in range(lo, hi + 1)
        )
    elif n == 2146:
        (lo, hi), start, k = rest
        dist = {tuple(start): 0}
        for _ in range(len(a) * len(a[0])):
            for (i, j), d in list(dist.items()):
                for x, y in DIRS:
                    u, v = i + x, j + y
                    if (
                        0 <= u < len(a)
                        and 0 <= v < len(a[0])
                        and a[u][v]
                        and d + 1 < dist.get((u, v), 1000)
                    ):
                        dist[u, v] = d + 1
        items = sorted(
            (d, a[i][j], i, j) for (i, j), d in dist.items() if lo <= a[i][j] <= hi
        )
        want = [[i, j] for d, x, i, j in items[:k]]
    elif n == 2147:
        want = 0
        for cuts in subsets(range(1, len(a))):
            points = (0,) + cuts + (len(a),)
            want += all(a[i:j].count("S") == 2 for i, j in zip(points, points[1:]))
    elif n == 2148:
        want = sum(any(y < x for y in a) and any(y > x for y in a) for x in a)
    elif n == 2149:
        want = list(
            chain.from_iterable(zip([x for x in a if x > 0], [x for x in a if x < 0]))
        )
    elif n == 2150:
        want = [x for x in a if sum(abs(y - x) <= 1 for y in a) == 1]
    elif n == 2151:
        want = max(
            len(s)
            for s in subsets(range(len(a)))
            if all(v == 2 or v == (j in s) for i in s for j, v in enumerate(a[i]))
        )
    elif n == 2154:
        want = rest[0]
        while want in a:
            want *= 2
    elif n == 2155:
        score = [a[:i].count(0) + sum(a[i:]) for i in range(len(a) + 1)]
        want = [i for i, v in enumerate(score) if v == max(score)]
    elif n == 2156:
        p, m, k, h = rest
        want = next(
            s
            for s in segments(a)
            if len(s) == k
            and sum((ord(c) - 96) * p**i for i, c in enumerate(s)) % m == h
        )
    elif n == 2157:
        unseen = list(map(set, a))
        sizes = []
        while unseen:
            q = [unseen.pop()]
            for x in q:
                for i in range(len(unseen) - 1, -1, -1):
                    y = unseen[i]
                    if max(len(y - x), len(x - y)) <= 1:
                        q.append(unseen.pop(i))
            sizes.append(len(q))
        want = [len(sizes), max(sizes)]
    elif n == 2160:
        want = min(
            int("".join(s[:i])) + int("".join(s[i:]))
            for s in permutations(str(a))
            for i in range(1, 4)
        )
    elif n == 2161:
        want = sorted(a, key=lambda x: (x > rest[0]) - (x < rest[0]))
    elif n == 2162:
        move, push, sec = rest
        want = float("inf")
        for i in range(1, 10000):
            if i // 100 * 60 + i % 100 != sec:
                continue
            for k in range(len(str(i)), 5):
                s = str(i).zfill(k)
                want = min(
                    want, k * push + move * sum(x != y for x, y in zip(str(a) + s, s))
                )
    elif n == 2163:
        k = len(a) // 3
        want = min(sum(p[:k]) - sum(p[k:]) for p in combinations(a, 2 * k))
    elif n == 2164:
        xs = sorted(a[::2], reverse=True)
        ys = sorted(a[1::2])
        want = [(xs if i % 2 == 0 else ys).pop() for i in range(len(a))]
    elif n == 2165:
        want = min(
            int("".join(p)) * (1 if a >= 0 else -1)
            for p in permutations(str(abs(a)))
            if p[0] != "0" or a == 0
        )
    elif n == 2169:
        b = rest[0]
        want = 0
        while a * b:
            if a > b:
                a -= b
            else:
                b -= a
            want += 1
    elif n == 2170:
        want = min(
            sum(x != (p if i % 2 == 0 else q) for i, x in enumerate(a))
            for p, q in permutations(set(a) | {-1, -2}, 2)
        )
    elif n == 2171:
        want = min(sum(x if x < z else x - z for x in a) for z in range(1, max(a) + 1))
    elif n == 2172:
        k = rest[0]

        @lru_cache(None)
        def place(i, openings):
            if i == len(a):
                return 0
            return max(
                (a[i] & j) + place(i + 1, openings[: j - 1] + (c - 1,) + openings[j:])
                for j, c in enumerate(openings, 1)
                if c
            )

        want = place(0, (2,) * k)
    elif n == 2176:
        want = sum(
            a[i] == a[j] and i * j % rest[0] == 0
            for i, j in combinations(range(len(a)), 2)
        )
    elif n == 2177:
        want = next(
            ([x, x + 1, x + 2] for x in range(-1, a + 1) if x + x + 1 + x + 2 == a), []
        )
    elif n == 2179:
        b = rest[0]
        want = sum(
            b.index(x) < b.index(y) < b.index(z) for x, y, z in combinations(a, 3)
        )
    elif n == 2180:
        want = sum(sum(map(int, str(i))) % 2 == 0 for i in range(1, a + 1))
    elif n == 2181:
        want = [sum(g) for val, g in groupby(a, bool) if val]
    elif n == 2182:
        limit = rest[0]

        @lru_cache(None)
        def play(items, last, used):
            return max(
                (
                    ch
                    + play(items.replace(ch, "", 1), ch, used + 1 if ch == last else 1)
                    for ch in set(items)
                    if ch != last or used < limit
                ),
                default="",
            )

        want = play("".join(sorted(a)), "", 0)
    elif n == 2183:
        want = sum(x * y % rest[0] == 0 for x, y in combinations(a, 2))
    elif n == 2187:
        want = next(
            t
            for t in range(1, rest[0] * min(a) + 1)
            if sum(t // x for x in a) >= rest[0]
        )
    elif n == 2188:
        change, laps = rest

        @lru_cache(None)
        def race(i):
            if i == 0:
                return 0
            return min(
                sum(f * r**x for x in range(k)) + race(i - k) + change * (i > k)
                for k in range(1, i + 1)
                for f, r in a
            )

        want = race(laps)
    elif n == 2190:
        following = [y for x, y in zip(a, a[1:]) if x == rest[0]]
        want = max(set(following), key=following.count)
        t.assertEqual(
            sum(following.count(x) == following.count(want) for x in set(following)), 1
        )
    elif n == 2191:

        def key(x):
            if x == 0:
                return a[0]
            ans = 0
            power = 1
            while x:
                x, d = divmod(x, 10)
                ans += a[d] * power
                power *= 10
            return ans

        want = sorted(rest[0], key=key)
    elif n == 2192:
        want = [[] for _ in range(a)]
        for start in range(a):
            q = [start]
            for u in q:
                for x, y in rest[0]:
                    if x == u and y not in q:
                        q.append(y)
                        want[y].append(start)
    elif n == 2193:
        q = [(a, 0)]
        seen = {a}
        for s, d in q:
            if s == s[::-1]:
                want = d
                break
            for i in range(len(s) - 1):
                x = s[:i] + s[i : i + 2][::-1] + s[i + 2 :]
                if x not in seen:
                    seen.add(x)
                    q.append((x, d + 1))
    elif n == 2194:
        want = [
            c + d
            for c in string.ascii_uppercase
            for d in "123456789"
            if a[0] <= c <= a[3] and a[1] <= d <= a[4]
        ]
    elif n == 2195:
        want = sum([x for x in range(1, max(a) + rest[0] + 1) if x not in a][: rest[0]])
    elif n == 2197:
        want = a.copy()
        while True:
            for i in reversed(range(len(want) - 1)):
                if math.gcd(want[i], want[i + 1]) > 1:
                    want[i : i + 2] = [math.lcm(*want[i : i + 2])]
                    break
            else:
                break
    elif n == 2200:
        x, k = rest
        want = [
            i
            for i in range(len(a))
            if any(y == x and abs(i - j) <= k for j, y in enumerate(a))
        ]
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
        if n == 2101:
            yield [[[ri(1, 15), ri(1, 15), ri(1, 10)] for _ in a]]
        elif n == 2102:
            ops = ["SORTracker"]
            args = [[]]
            g = j = 0
            for i in range(50):
                if g < j and ri(0, 2) == 0:
                    ops.append("get")
                    args.append([])
                    g += 1
                else:
                    ops.append("add")
                    args.append([chr(97 + j // 26) + chr(97 + j % 26), ri(1, 6)])
                    j += 1
            yield [ops, args]
        elif n == 2103:
            yield ["".join(r.choice("RGB") + str(ri(0, m)) for i in range(size * 3))]
        elif n == 2104:
            yield [nums(size, -5, 5)]
        elif n == 2105:
            yield [a, max(a) + ri(0, 8), max(a) + ri(0, 8)]
        elif n == 2106:
            yield [
                [[x, ri(1, 8)] for x in sorted(r.sample(range(15), size))],
                ri(0, 15),
                ri(0, 9),
            ]
        elif n == 2108:
            yield [[word(ri(1, 6)) for x in a]]
        elif n == 2109:
            yield [word(size), sorted(r.sample(range(size), ri(1, size)))]
        elif n in (2110, 2121, 2170, 2171):
            yield [a]
        elif n == 2111:
            yield [a, ri(1, size)]
        elif n == 2114:
            yield [[" ".join(word(ri(1, 5)) for _ in range(x)) for x in a]]
        elif n == 2115:
            recipes = list(string.ascii_lowercase[:size])
            stock = list("xyz")
            yield [
                recipes,
                [
                    r.sample([y for y in recipes if x != y] + stock + ["w"], ri(1, 3))
                    for x in recipes
                ],
                stock,
            ]
        elif n == 2116:
            yield [word(size, "()"), word(size, "01")]
        elif n == 2117:
            x = ri(1, 9900)
            yield [x, x + ri(0, 80)]
        elif n == 2119:
            yield [ri(0, 1000) * r.choice([1, 1, 10])]
        elif n == 2120:
            yield [m, [ri(0, m - 1), ri(0, m - 1)], word(size * 2, "LRUD")]
        elif n == 2122:
            k = ri(1, 8)
            v = [x + offset for x in a for offset in [0, 2 * k]]
            r.shuffle(v)
            yield [v]
        elif n == 2124:
            yield [word(size, "ab")]
        elif n == 2125:
            yield [[word(h, "01") for i in range(m)]]
        elif n == 2126:
            yield [ri(1, 8), a]
        elif n == 2127:
            k = ri(2, 7)
            yield [[r.choice([j for j in range(k) if j != i]) for i in range(k)]]
        elif n == 2129:
            yield [" ".join(word(ri(1, 7), "abCD") for _ in a)]
        elif n == 2130:
            yield [nums(2 * m)]
        elif n == 2131:
            yield [[word(2) for x in range(ri(1, 6))]]
        elif n == 2132:
            yield [
                [[int(ri(0, 3) == 0) for j in range(h)] for i in range(m)],
                ri(1, m + 1),
                ri(1, h + 1),
            ]
        elif n == 2133:
            yield [
                [
                    r.sample(range(1, m + 1), m) if ri(0, 1) else nums(m, 1, m)
                    for i in range(m)
                ]
            ]
        elif n in (2134, 2155):
            yield [nums(size, 0, 1)]
        elif n == 2135:
            yield [["".join(r.sample("abcde", ri(1, 5))) for i in a] for j in range(2)]
        elif n == 2136:
            yield [nums(m + 1), nums(m + 1)]
        elif n == 2138:
            yield [word(size), ri(1, size + 2), word(1)]
        elif n == 2139:
            yield [ri(1, 80), ri(0, 6)]
        elif n == 2140:
            yield [[[x, ri(1, 4)] for x in a]]
        elif n == 2141:
            yield [ri(1, size), nums(size, 1, 50)]
        elif n == 2144:
            yield [a[:7]]
        elif n == 2145:
            yield [nums(size, -5, 5), ri(-12, 0), ri(0, 10)]
        elif n == 2146:
            grid = [nums(h, 0, 6) for _ in range(m)]
            p, q = ri(0, m - 1), ri(0, h - 1)
            grid[p][q] = ri(1, 5)
            yield [grid, [ri(2, 4), ri(4, 6)], [p, q], ri(1, m * h)]
        elif n == 2147:
            yield [word(size, "SP")]
        elif n == 2148:
            yield [nums(size, -2, 2)]
        elif n == 2149:
            data = a + nums(size, -6, -1)
            r.shuffle(data)
            yield [data]
        elif n == 2150:
            yield [nums(size, 0, 10)]
        elif n == 2151:
            yield [
                [[2 if i == j else ri(0, 2) for i in range(size)] for j in range(size)]
            ]
        elif n == 2154:
            yield [a, ri(1, 7)]
        elif n == 2156:
            p, mod, k = ri(1, 16), ri(1, 41), ri(1, size)
            s = word(size, "abcdxyz")
            j = ri(0, size - k)
            yield [
                s,
                p,
                mod,
                k,
                sum((ord(c) - 96) * p**i for i, c in enumerate(s[j : j + k])) % mod,
            ]
        elif n == 2157:
            yield [["".join(r.sample("abcdefgh", ri(1, 6))) for x in a]]
        elif n == 2160:
            yield [ri(1000, 9999)]
        elif n == 2161:
            yield [a, r.choice(a)]
        elif n == 2162:
            yield [ri(0, 9), m, h, ri(1, 6039)]
        elif n == 2163:
            yield [nums(3 * ri(1, 4))]
        elif n == 2164:
            yield [a]
        elif n == 2165:
            yield [ri(-99999, 99999)]
        elif n == 2166:
            ops = ["Bitset"]
            args = [[m]]
            for i in range(30):
                op = r.choice(["fix", "unfix", "flip", "count", "all", "one"])
                ops.append(op)
                args.append([ri(0, m - 1)] if op in ["fix", "unfix"] else [])
            yield [ops + ["toString"], args + [[]]]
        elif n == 2169:
            yield nums(2, 0, 200)
        elif n == 2172:
            yield [nums(ri(1, 2 * m), 1, 15), m]
        elif n in (2176, 2183):
            yield [a, ri(1, 20)]
        elif n == 2177:
            yield [ri(0, 210)]
        elif n == 2179:
            yield [r.sample(range(size), size), r.sample(range(size), size)]
        elif n == 2180:
            yield [ri(1, 1000)]
        elif n == 2181:
            yield [[0] + [v for i in range(m) for v in nums(ri(1, 5)) + [0]]]
        elif n == 2182:
            yield [word(size, "aabc"), ri(1, size)]
        elif n == 2187:
            yield [a, ri(1, 40)]
        elif n == 2188:
            yield [[[x, ri(2, 6)] for x in a], ri(1, 25), ri(1, 10)]
        elif n == 2190:
            b = [50, h, 50, h] + [x for x in a] + [50, m]
            yield [b, 50]
        elif n == 2191:
            yield [r.sample(range(10), 10), nums(size, 0, 9999) + [0]]
        elif n == 2192:
            order = r.sample(range(size), size)
            yield [size, [[u, v] for u, v in combinations(order, 2) if ri(0, 2) == 0]]
        elif n == 2193:
            b = list(word(ri(1, 4)) * 2 + word(ri(0, 1)))
            r.shuffle(b)
            yield ["".join(b)]
        elif n == 2194:
            x, y = sorted(r.choices("ABCDEFGHIJK", k=2))
            p, q = sorted(r.choices("123456789", k=2))
            yield [x + p + ":" + y + q]
        elif n == 2195:
            yield [a, ri(1, 20)]
        elif n == 2196:
            keys = r.sample(range(1, 100), size)
            available = [(keys[0], 0), (keys[0], 1)]
            edges = []
            for x in keys[1:]:
                v, left = available.pop(ri(0, len(available) - 1))
                edges.append([v, x, left])
                available.extend([(x, 0), (x, 1)])
            r.shuffle(edges)
            yield [edges]
        elif n == 2197:
            yield [a]
        elif n == 2200:
            yield [a, r.choice(a), ri(1, size)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        2101,
        2102,
        2103,
        2104,
        2105,
        2106,
        2108,
        2109,
        2110,
        2111,
        2114,
        2115,
        2116,
        2117,
        2119,
        2120,
        2121,
        2122,
        2124,
        2125,
        2126,
        2127,
        2129,
        2130,
        2131,
        2132,
        2133,
        2134,
        2135,
        2136,
        2138,
        2139,
        2140,
        2141,
        2144,
        2145,
        2146,
        2147,
        2148,
        2149,
        2150,
        2151,
        2154,
        2155,
        2156,
        2157,
        2160,
        2161,
        2162,
        2163,
        2164,
        2165,
        2166,
        2169,
        2170,
        2171,
        2172,
        2176,
        2177,
        2179,
        2180,
        2181,
        2182,
        2183,
        2187,
        2188,
        2190,
        2191,
        2192,
        2193,
        2194,
        2195,
        2196,
        2197,
        2200,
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
