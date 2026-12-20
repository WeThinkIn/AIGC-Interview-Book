"""CN samples and independent small-case oracles, twentyfirst group."""

import sys, unittest, random, math, re, heapq
from collections import deque, defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product, chain
from pathlib import Path
from functools import lru_cache, reduce

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode, ListNode, linked, collect
from test_tenth import segments

BATCH = Batch("twentyfirst", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from operator import or_


def design(t, n, fn, ops, ps):
    obj = fn(*deepcopy(ps[0]))
    out = [None]
    if n == 2013:
        points = []
    if n == 2034:
        quotes = {}
    if n == 2043:
        cash = dict(enumerate(ps[0][0], 1))
    if n == 2069:
        w, h = ps[0]
        i = j = d = 0
        dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    if n == 2080:
        data = ps[0][0]
    for op, p in zip(ops[1:], ps[1:], strict=True):
        got = getattr(obj, op)(*p)
        want = None
        if n == 2013:
            if op == "add":
                points.append(tuple(p[0]))
            else:
                x, y = p[0]
                want = sum(
                    points.count((x, v)) * points.count((u, y))
                    for u, v in points
                    if x != u and abs(x - u) == abs(y - v)
                )
        if n == 2034:
            if op == "update":
                quotes[p[0]] = p[1]
            elif op == "current":
                want = quotes[max(quotes)]
            elif op == "maximum":
                want = max(quotes.values())
            else:
                want = min(quotes.values())
        if n == 2043:
            want = all(x in cash for x in p[:-1]) and (
                op == "deposit" or cash[p[0]] >= p[-1]
            )
            if want:
                if op != "deposit":
                    cash[p[0]] -= p[-1]
                if op != "withdraw":
                    cash[p[-2]] += p[-1]
        if n == 2069:
            if op == "step":
                for _ in range(p[0]):
                    dx, dy = dirs[d]
                    if not (0 <= i + dx < w and 0 <= j + dy < h):
                        d = (d + 1) % 4
                        dx, dy = dirs[d]
                    i += dx
                    j += dy
            elif op == "getPos":
                want = [i, j]
            else:
                want = ["East", "North", "West", "South"][d]
        if n == 2080:
            l, r, x = p
            want = data[l : r + 1].count(x)
        t.assertEqual(got, want, (n, op, p))
        out.append(got)
    return out


def game(a):
    @lru_cache(None)
    def play(state, total, alice):
        if not state:
            return False
        vals = []
        for x in set(state):
            rest = list(state)
            rest.remove(x)
            mod = (total + x) % 3
            vals.append(not alice if not mod else play(tuple(rest), mod, not alice))
        return any(vals) if alice else all(vals)

    return play(tuple(sorted(x % 3 for x in a)), 0, True)


def bracket(s):
    @lru_cache(None)
    def rec(t):
        if len(t) == 1:
            return {int(t)}
        return {
            (a + b if t[i] == "+" else a * b)
            for i in range(1, len(t), 2)
            for a in rec(t[:i])
            for b in rec(t[i + 1 :])
        }

    return rec(s)


def moves_chess(pieces, positions):
    def choices(piece, start):
        x, y = start
        for i, j in product(range(1, 9), repeat=2):
            a, b = i - x, j - y
            if not (
                (piece != "bishop" and a * b == 0)
                or (piece != "rook" and abs(a) == abs(b))
            ):
                continue
            yield [
                (
                    x + min(t, abs(a)) * ((a > 0) - (a < 0)),
                    y + min(t, abs(b)) * ((b > 0) - (b < 0)),
                )
                for t in range(8)
            ]

    return sum(
        all(len(set(pos)) == len(pieces) for pos in zip(*paths))
        for paths in product(*(choices(p, q) for p, q in zip(pieces, positions)))
    )


def encoded(s):
    if not s:
        yield ""
        return
    if s[0].isalpha():
        for tail in encoded(s[1:]):
            yield s[0] + tail
    else:
        for end in range(1, len(s) + 1):
            if not s[end - 1].isdigit():
                break
            for tail in encoded(s[end:]):
                yield "?" * int(s[:end]) + tail


def same(a, b):
    return any(
        len(s) == len(t) and all(x == y or "?" in (x, y) for x, y in zip(s, t))
        for s in encoded(a)
        for t in encoded(b)
    )


def assigned(tasks, workers, pills, boost):
    @lru_cache(None)
    def go(i, used, p):
        if i == len(tasks):
            return 0
        ans = go(i + 1, used, p)
        for j, v in enumerate(workers):
            if not used >> j & 1 and v + boost >= tasks[i] and (v >= tasks[i] or p):
                ans = max(ans, 1 + go(i + 1, used | 1 << j, p - (v < tasks[i])))
        return ans

    return go(0, 0, pills)


def check(t, n, fn, args, expected, public):
    a, *more = args
    b = more[0] if more else None
    c = more[1] if len(more) > 1 else None
    if n in (2013, 2034, 2043, 2069, 2080):
        vals = design(t, n, fn, a, b)
        if expected is not None:
            t.assertEqual(vals, expected)
        return
    if n in (2058, 2074, 2095):
        head, row = linked(a)
        got = fn(head)
        if n != 2058:
            output = collect(got)
            if n == 2074:
                want = []
                size = 1
                while row:
                    part, row = row[:size], row[size:]
                    want.extend(part if len(part) % 2 else part[::-1])
                    size += 1
            else:
                want = row[: len(a) // 2] + row[len(a) // 2 + 1 :]
            t.assertEqual(output, want)
            if expected is not None:
                t.assertEqual([x.val for x in output], expected)
            return
    elif n == 2096:
        root = tree(a)
        got = fn(root, b, c)
        sides = defaultdict(list)
        for v in nodes(root):
            for child, label in [(v.left, "L"), (v.right, "R")]:
                if child:
                    sides[v.val].append((child.val, label))
                    sides[child.val].append((v.val, "U"))
        q = [(b, "")]
        seen = {b}
        for u, path in q:
            if u == c:
                t.assertEqual(path, got)
                if expected is not None:
                    t.assertEqual(path, expected)
                return
            for v, z in sides[u]:
                if v not in seen:
                    q.append((v, path + z))
                    seen.add(v)
        raise AssertionError(args)
    else:
        got = fn(*deepcopy(args))
    if n == 2097:
        t.assertCountEqual(list(map(tuple, got)), list(map(tuple, a)))
        t.assertTrue(all(u[1] == v[0] for u, v in zip(got, got[1:])))
        return
    if n == 2099:
        it = iter(a)
        t.assertTrue(all(v in it for v in got))
        t.assertEqual(len(got), b)
        t.assertEqual(sum(got), sum(sorted(a)[-b:]))
        return
    if public and expected is not None:
        if n in (2007, 2092, 2100):
            t.assertCountEqual(got, expected)
        else:
            t.assertEqual(got, expected)
        return
    if n == 2001:
        want = sum(x * v == y * u for (x, y), (u, v) in combinations(a, 2))
    elif n == 2002:
        p = [
            v
            for v in subsets(range(len(a)))
            if (s := "".join(a[i] for i in v)) == s[::-1]
        ]
        want = max(
            len(x) * len(y) for x, y in combinations(p, 2) if set(x).isdisjoint(y)
        )
    elif n == 2003:
        descendants = [set() for _ in a]
        for i, x in enumerate(b):
            while i != -1:
                descendants[i].add(x)
                i = a[i]
        want = [min(set(range(1, len(a) + 2)) - s) for s in descendants]
    elif n == 2006:
        want = sum(abs(x - y) == b for x, y in combinations(a, 2))
    elif n == 2007:
        possible = any(
            sorted(list(v) + [x * 2 for x in v]) == sorted(a)
            for v in combinations(a, len(a) // 2)
        )
        if possible:
            t.assertCountEqual(a, got + [x * 2 for x in got])
        else:
            t.assertFalse(got)
        return
    elif n == 2008:
        want = max(
            sum(y - x + p for x, y, p in row)
            for row in subsets(b)
            if all(u[1] <= v[0] or v[1] <= u[0] for u, v in combinations(row, 2))
        )
    elif n == 2009:
        want = min(len(a) - len(set(a).intersection(range(x, x + len(a)))) for x in a)
    elif n == 2011:
        want = sum(1 if "+" in x else -1 for x in a)
    elif n == 2012:
        want = sum(
            2
            if max(a[:i]) < a[i] < min(a[i + 1 :])
            else int(a[i - 1] < a[i] < a[i + 1])
            for i in range(1, len(a) - 1)
        )
    elif n == 2014:

        def ok(v):
            it = iter(a)
            return all(x in it for x in v * b)

        want = "".join(max((v for v in subsets(a) if ok(v)), key=lambda v: (len(v), v)))
    elif n == 2016:
        want = max((y - x for x, y in combinations(a, 2) if y > x), default=-1)
    elif n == 2017:
        m = len(a[0])

        def take(i, j):
            return sum(a[0][i + 1 : j + 1]) + sum(a[1][j:i])

        want = min(max(take(i, j) for j in range(m)) for i in range(m))
    elif n == 2018:

        def at(i, j):
            return a[i][j] if 0 <= i < len(a) and 0 <= j < len(a[0]) else "#"

        want = any(
            at(i - d, j - e) == at(i + len(b) * d, j + len(b) * e) == "#"
            and all(at(i + t * d, j + t * e) in (" ", x) for t, x in enumerate(b))
            for i, j, (d, e) in product(range(len(a)), range(len(a[0])), DIRS)
        )
    elif n == 2019:
        correct = sum(math.prod(map(int, t.split("*"))) for t in a.split("+"))
        possible = bracket(a)
        want = sum(5 if x == correct else 2 if x in possible else 0 for x in b)
    elif n == 2022:
        want = (
            [[a[i * c + j] for j in range(c)] for i in range(b)]
            if len(a) == b * c
            else []
        )
    elif n == 2023:
        want = sum(x + y == b for x, y in permutations(a, 2))
    elif n == 2024:
        want = max(len(v) for v in segments(a) if min(v.count(c) for c in "TF") <= b)
    elif n == 2025:

        def split(v):
            return sum(sum(v[:i]) == sum(v[i:]) for i in range(1, len(v)))

        want = max(
            [split(a)] + [split(a[:i] + [b] + a[i + 1 :]) for i in range(len(a))]
        )
    elif n == 2027:
        bad = {i for i, x in enumerate(a) if x == "X"}
        want = min(
            len(v)
            for v in subsets(range(len(a) - 2))
            if all(any(j <= i < j + 3 for j in v) for i in bad)
        )
    elif n == 2029:
        want = game(a)
    elif n == 2030:
        want = min("".join(v) for v in combinations(a, b) if v.count(c) >= args[-1])
    elif n == 2033:
        nums = list(chain.from_iterable(a))
        want = min(
            (
                sum(abs(x - y) // b for x in nums)
                for y in range(min(nums), max(nums) + 1)
                if all((x - y) % b == 0 for x in nums)
            ),
            default=-1,
        )
    elif n == 2035:
        want = min(abs(2 * sum(v) - sum(a)) for v in combinations(a, len(a) // 2))
    elif n == 2037:
        want = min(sum(abs(x - y) for x, y in zip(v, b)) for v in permutations(a))
    elif n == 2038:

        @lru_cache(None)
        def win(s, player):
            return any(
                not win(s[:i] + s[i + 1 :], 1 - player)
                for i in range(1, len(s) - 1)
                if s[i - 1 : i + 2] == "AB"[player] * 3
            )

        want = win(a, 0)
    elif n == 2039:
        dist = [math.inf] * len(b)
        dist[0] = 0
        for _ in b:
            for u, v in a:
                dist[u] = min(dist[u], dist[v] + 1)
                dist[v] = min(dist[v], dist[u] + 1)
        want = 1 + max(
            t + dist[i] * 2
            for i in range(1, len(b))
            for t in range(0, dist[i] * 2, b[i])
        )
    elif n == 2040:
        want = sorted(x * y for x in a for y in b)[c - 1]
    elif n == 2042:
        values = list(map(int, re.findall(r"[0-9]+", a)))
        want = values == sorted(set(values))
    elif n == 2044:
        want = sum(reduce(or_, v, 0) == reduce(or_, a) for v in subsets(a) if v)
    elif n == 2045:
        now = visits = 0
        cur = {1}
        for _ in range(2 * a + 5):
            while now // args[-1] % 2:
                now += 1
            now += c
            cur = {x + y - u for u in cur for x, y in b if u in (x, y)}
            visits += a in cur
            if visits == 2:
                want = now
                break
    elif n == 2048:
        want = a + 1
        while not all(str(want).count(x) == int(x) for x in set(str(want))):
            want += 1
    elif n == 2049:

        def score(u):
            free = set(range(len(a))) - {u}
            value = 1
            while free:
                q = [free.pop()]
                for v in q:
                    for x in list(free):
                        if a[v] == x or a[x] == v:
                            free.remove(x)
                            q.append(x)
                value *= len(q)
            return value

        scores = list(map(score, range(len(a))))
        want = scores.count(max(scores))
    elif n == 2050:

        def time(i):
            return c[i - 1] + max((time(x) for x, y in b if y == i), default=0)

        want = max(time(i) for i in range(1, a + 1))
    elif n == 2053:
        unique = [x for x in a if a.count(x) == 1]
        want = unique[b - 1] if len(unique) >= b else ""
    elif n == 2054:
        want = max(
            [x[2] for x in a]
            + [x[2] + y[2] for x, y in permutations(a, 2) if x[1] < y[0]]
        )
    elif n == 2055:
        want = [a[i : j + 1].strip("*").count("*") for i, j in b]
    elif n == 2056:
        want = moves_chess(a, b)
    elif n == 2057:
        want = next((i for i, v in enumerate(a) if str(i)[-1] == str(v)), -1)
    elif n == 2058:
        gaps = [
            j - i
            for i, j in combinations(
                [
                    i
                    for i in range(1, len(a) - 1)
                    if (a[i] - a[i - 1]) * (a[i] - a[i + 1]) > 0
                ],
                2,
            )
        ]
        want = [min(gaps), max(gaps)] if gaps else [-1, -1]
    elif n == 2059:
        frontier = {b}
        seen = set()
        d = 0
        while frontier and c not in frontier:
            seen |= frontier
            frontier = {
                v
                for x in frontier
                if 0 <= x <= 1000
                for y in a
                for v in (x - y, x + y, x ^ y)
            } - seen
            d += 1
        want = d if c in frontier else -1
    elif n == 2060:
        want = same(a, b)
    elif n == 2062:
        want = sum(set(s) == set("aeiou") for s in segments(a))
    elif n == 2063:
        want = sum(x in "aeiou" for s in segments(a) for x in s)
    elif n == 2064:
        want = next(
            i for i in range(1, max(b) + 1) if sum(math.ceil(x / i) for x in b) <= a
        )
    elif n == 2065:

        def walk(path, d):
            values = [sum(a[x] for x in set(path)) if path[-1] == 0 else 0]
            for x, y, v in b:
                if path[-1] in (x, y) and d >= v:
                    values.append(walk(path + [x + y - path[-1]], d - v))
            return max(values)

        want = walk([0], c)
    elif n == 2068:
        want = all(abs(a.count(x) - b.count(x)) <= 3 for x in set(a + b))
    elif n == 2070:
        want = [max((v for p, v in a if p <= t), default=0) for t in b]
    elif n == 2071:
        want = assigned(*args)
    elif n == 2073:
        q = deque(enumerate(a))
        want = 0
        while q:
            i, x = q.popleft()
            want += 1
            if x > 1:
                q.append((i, x - 1))
            elif i == b:
                break
    elif n == 2075:
        width = len(a) // b
        mat = [a[i * width : (i + 1) * width] for i in range(b)]
        want = "".join(
            mat[i][i + j] for j in range(width) for i in range(b) if i + j < width
        ).rstrip()
    elif n == 2076:
        groups = [{i} for i in range(a)]
        want = []
        for x, y in c:
            group = groups[x] | groups[y]
            ok = all(not set(rel).issubset(group) for rel in b)
            want.append(ok)
            if ok:
                for i in group:
                    groups[i] = group
    elif n == 2078:
        want = max(j - i for i, j in combinations(range(len(a)), 2) if a[i] != a[j])
    elif n == 2079:
        want = pos = 0
        water = b
        for i, x in enumerate(a, 1):
            if x > water:
                want += pos
                pos = 0
                water = b
            want += i - pos
            pos = i
            water -= x
    elif n == 2081:

        def digits(n):
            s = ""
            while n:
                s += str(n % a)
                n //= a
            return s

        want = 0
        for x in range(1, 10**5):
            s = digits(x)
            if str(x) == str(x)[::-1] and s == s[::-1]:
                want += x
                b -= 1
                if not b:
                    break
        t.assertEqual(b, 0)
    elif n == 2085:
        want = sum(a.count(x) == b.count(x) == 1 for x in set(a))
    elif n == 2086:
        spaces = [i for i, x in enumerate(a) if x == "."]
        want = next(
            (
                len(s)
                for s in subsets(spaces)
                if all(x == "." or i - 1 in s or i + 1 in s for i, x in enumerate(a))
            ),
            -1,
        )
    elif n == 2087:
        cols = args[-1]
        heap = [(0, tuple(a))]
        seen = set()
        while heap:
            v, p = heapq.heappop(heap)
            if list(p) == b:
                want = v
                break
            if p in seen:
                continue
            seen.add(p)
            for x, y in DIRS:
                i, j = p[0] + x, p[1] + y
                if 0 <= i < len(c) and 0 <= j < len(cols):
                    heapq.heappush(heap, (v + (c[i] if x else cols[j]), (i, j)))
    elif n == 2088:
        want = 0
        for i, row in enumerate(a):
            for j, v in enumerate(row):
                for d in (-1, 1):
                    for half in range(1, min(j, len(row) - 1 - j) + 1):
                        if not 0 <= i + half * d < len(a):
                            break
                        if all(
                            a[i + d * x][y]
                            for x in range(half + 1)
                            for y in range(j - x, j + x + 1)
                        ):
                            want += 1
    elif n == 2089:
        want = [i for i, v in enumerate(sorted(a)) if v == b]
    elif n == 2090:
        want = [
            sum(a[i - b : i + b + 1]) // (2 * b + 1) if b <= i < len(a) - b else -1
            for i in range(len(a))
        ]
    elif n == 2091:
        want = min(
            i + len(a) - j
            for i in range(len(a) + 1)
            for j in range(i, len(a) + 1)
            if min(a) not in a[i:j] and max(a) not in a[i:j]
        )
    elif n == 2092:
        known = {0, c}
        for time in sorted({z for x, y, z in b}):
            for _ in range(a):
                for x, y, z in b:
                    if z == time and (x in known or y in known):
                        known.update([x, y])
        t.assertCountEqual(got, known)
        return
    elif n == 2094:
        want = sorted(
            {x * 100 + y * 10 + z for x, y, z in permutations(a, 3) if x and z % 2 == 0}
        )
    elif n == 2100:
        want = [
            i
            for i in range(b, len(a) - b)
            if a[i - b : i + 1] == sorted(a[i - b : i + 1], reverse=True)
            and a[i : i + b + 1] == sorted(a[i : i + b + 1])
        ]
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
        if n == 2001:
            yield [[nums(2) for i in a]]
        elif n == 2002:
            yield [word(size)]
        elif n == 2003:
            yield [
                [-1] + [ri(0, i - 1) for i in range(1, size)],
                r.sample(range(1, 15), size),
            ]
        elif n == 2006:
            yield [a, ri(1, 9)]
        elif n == 2007:
            v = nums(m, 0, 8)
            x = v + [2 * y for y in v] if ri(0, 1) else nums(size, 0, 10)
            r.shuffle(x)
            yield [x]
        elif n == 2008:
            yield [12, [sorted(r.sample(range(1, 13), 2)) + [x] for x in a]]
        elif n == 2009:
            yield [a]
        elif n == 2011:
            yield [r.choices(["--X", "++X", "X++", "X--"], k=size)]
        elif n == 2012:
            yield [a]
        elif n == 2013:
            ops = ["DetectSquares"] + r.choices(["add", "add", "count"], k=38)
            yield [ops, [[]] + [[nums(2, 0, 3)] for x in ops[1:]]]
        elif n == 2014:
            yield [word(size), ri(2, 4)]
        elif n == 2016:
            yield [a]
        elif n == 2017:
            yield [[a, nums(size)]]
        elif n == 2018:
            yield [
                [list(word(h, "ab##  ")) for _ in range(m)],
                word(ri(1, max(m, h)), "ab"),
            ]
        elif n == 2019:
            text = "".join(str(ri(0, 3)) + r.choice("+*") for j in range(m)) + str(
                ri(0, 3)
            )
            yield [text, nums(size, 0, 30) + list(bracket(text))]
        elif n == 2022:
            yield [a, m, h] if ri(0, 1) else [a, 1, len(a)]
        elif n == 2023:
            w = [word(ri(1, 3), "12") for _ in a]
            yield [w, r.choice(w) + r.choice(w)]
        elif n == 2024:
            yield [word(size, "TF"), ri(1, size)]
        elif n == 2025:
            yield [nums(size, -4, 4), ri(-4, 4)]
        elif n == 2027:
            yield [word(size, "OX")]
        elif n == 2029:
            yield [a]
        elif n == 2030:
            s = word(size)
            ch = r.choice(s)
            k = ri(1, len(s))
            yield [s, k, ch, ri(1, min(k, s.count(ch)))]
        elif n == 2033:
            yield [[nums(m) for _ in range(h)], ri(1, 4)]
        elif n == 2034:
            ops = ["StockPrice", "update"] + r.choices(
                ["update", "current", "minimum", "maximum"], k=38
            )
            yield [ops, [([ri(1, 5), ri(1, 22)] if x == "update" else []) for x in ops]]
        elif n == 2035:
            yield [nums(m * 2, -10, 10)]
        elif n == 2037:
            yield [nums(m), nums(m)]
        elif n == 2038:
            yield [word(size, "AB")]
        elif n == 2039:
            edges = {(ri(0, i - 1), i) for i in range(1, size)}
            edges.update(tuple(sorted(r.sample(range(size), 2))) for _ in range(m))
            yield [sorted(edges), [0] + nums(size - 1)]
        elif n == 2040:
            yield [sorted(nums(size, -5, 5)), sorted(nums(m, -5, 5)), ri(1, m * size)]
        elif n == 2042:
            yield [
                "abc "
                + " ".join(str(x) for x in (a if ri(0, 1) else sorted(set(a))))
                + " def 92"
            ]
        elif n == 2043:
            ops = ["Bank"] + r.choices(["deposit", "withdraw", "transfer"], k=40)
            yield [
                ops,
                [[a]]
                + [
                    nums(2 if x == "transfer" else 1, 1, size + 2) + [ri(0, 15)]
                    for x in ops[1:]
                ],
            ]
        elif n == 2044:
            yield [a]
        elif n == 2045:
            edges = {(ri(1, i - 1), i) for i in range(2, size + 1)}
            edges.update(
                tuple(sorted(r.sample(range(1, size + 1), 2))) for _ in range(m)
            )
            yield [size, sorted(edges), h, m]
        elif n == 2048:
            yield [ri(0, 4200)]
        elif n == 2049:
            yield [[-1] + [(i - 1) // 2 for i in range(1, size)]]
        elif n == 2050:
            v = list(combinations(range(1, size + 1), 2))
            yield [size, r.sample(v, ri(0, len(v))), a]
        elif n == 2053:
            yield [list(word(size, "abcde")), ri(1, size)]
        elif n == 2054:
            yield [[[v, v + ri(0, 5), x] for v, x in zip(a, nums(size))]]
        elif n == 2055:
            yield [word(size, "*|"), [sorted(nums(2, 0, size - 1)) for _ in a]]
        elif n == 2056:
            types = r.sample(["rook", "bishop", "queen"], ri(1, 2))
            yield [types, r.sample(list(product(range(1, 9), repeat=2)), len(types))]
        elif n == 2057:
            yield [nums(size, 0, 9)]
        elif n == 2058:
            yield [a]
        elif n == 2059:
            x = ri(0, 100)
            y = r.choice([ri(101, 130), -ri(1, 40), ri(1001, 1100)])
            yield [r.sample(range(-30, 31), m), x, y]
        elif n == 2060:

            def coded():
                return "".join(
                    word(ri(0, 2), "12") + word(1, "ab") for x in range(ri(1, 3))
                )

            yield [coded(), coded()]
        elif n == 2062:
            yield [word(16, "aeiouaebi")]
        elif n == 2063:
            yield [word(16, "aeiouabcdef")]
        elif n == 2064:
            yield [ri(size, size * 3), a]
        elif n == 2065:
            v = list(combinations(range(5), 2))
            yield [
                nums(5),
                [list(e) + [ri(10, 25)] for e in r.sample(v, size)],
                ri(10, 50),
            ]
        elif n == 2068:
            yield [word(size), word(size)]
        elif n == 2069:
            ops = ["Robot"] + r.choices(["step", "getDir", "getPos"], k=39)
            yield [
                ops,
                [[m + 1, h + 1]]
                + [[ri(1, 50)] if x == "step" else [] for x in ops[1:]],
            ]
        elif n == 2070:
            yield [[nums(2) for _ in a], nums(m)]
        elif n == 2071:
            yield [nums(m), nums(h), ri(0, h), ri(0, 10)]
        elif n == 2073:
            yield [a, ri(0, size - 1)]
        elif n == 2074:
            yield [nums(ri(1, 40))]
        elif n == 2075:
            width = size + m
            x = word(size, "ab  ") + "c" * m
            data = [[" "] * width for _ in range(m)]
            j = 0
            for t in range(width):
                for i in range(m):
                    if j < len(x):
                        data[i][t + i] = x[j]
                        j += 1
            last = max(j for row in data for j, c in enumerate(row) if c != " ")
            yield ["".join("".join(row[: last + 1]) for row in data), m]
        elif n == 2076:
            pairs = list(combinations(range(size), 2))
            yield [size, r.sample(pairs, m), r.choices(pairs, k=2 * size)]
        elif n == 2078:
            yield [[1, 2] + a]
        elif n == 2079:
            yield [a, max(a) + m]
        elif n == 2080:
            yield [
                ["RangeFreqQuery"] + ["query"] * 20,
                [[a]] + [sorted(nums(2, 0, size - 1)) + [ri(1, 12)] for _ in range(20)],
            ]
        elif n == 2081:
            yield [ri(2, 9), ri(1, 7)]
        elif n == 2085:
            yield [list(word(size)), list(word(m))]
        elif n == 2086:
            yield [word(size, "H.")]
        elif n == 2087:
            yield [
                [ri(0, m - 1), ri(0, h - 1)],
                [ri(0, m - 1), ri(0, h - 1)],
                nums(m),
                nums(h),
            ]
        elif n == 2088:
            yield [[r.choices([1, 1, 0], k=h + 3) for _ in range(m + 2)]]
        elif n == 2089:
            yield [a, ri(1, 12)]
        elif n == 2090:
            yield [a, ri(0, size)]
        elif n == 2091:
            yield [r.sample(range(-10, 11), size)]
        elif n == 2092:
            yield [
                size,
                [r.sample(range(size), 2) + [ri(1, 4)] for _ in range(size * 2)],
                ri(1, size - 1),
            ]
        elif n == 2094:
            yield [nums(size, 0, 9)]
        elif n == 2095:
            yield [nums(ri(1, 15))]
        elif n == 2096:
            yield [r.sample(range(1, size + 1), size), *r.sample(range(1, size + 1), 2)]
        elif n == 2097:
            row = r.sample(range(1, 24), size)
            if ri(0, 1):
                row.append(row[0])
            pairs = [list(p) for p in zip(row, row[1:])]
            r.shuffle(pairs)
            yield [pairs]
        elif n == 2099:
            yield [nums(size, -10, 10), ri(1, size)]
        elif n == 2100:
            yield [nums(size, 0, 5), ri(0, size // 2)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        2001,
        2002,
        2003,
        2006,
        2007,
        2008,
        2009,
        2011,
        2012,
        2013,
        2014,
        2016,
        2017,
        2018,
        2019,
        2022,
        2023,
        2024,
        2025,
        2027,
        2029,
        2030,
        2033,
        2034,
        2035,
        2037,
        2038,
        2039,
        2040,
        2042,
        2043,
        2044,
        2045,
        2048,
        2049,
        2050,
        2053,
        2054,
        2055,
        2056,
        2057,
        2058,
        2059,
        2060,
        2062,
        2063,
        2064,
        2065,
        2068,
        2069,
        2070,
        2071,
        2073,
        2074,
        2075,
        2076,
        2078,
        2079,
        2080,
        2081,
        2085,
        2086,
        2087,
        2088,
        2089,
        2090,
        2091,
        2092,
        2094,
        2095,
        2096,
        2097,
        2099,
        2100,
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
