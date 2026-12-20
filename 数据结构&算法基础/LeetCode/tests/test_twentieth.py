"""Check CN examples and independent oracles for 1901 to 2000."""

import sys, unittest, random, math, string
from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations, product, chain
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch

BATCH = Batch("twentieth", dict())
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from test_tenth import segments, blocks


def design(t, n, fn, ops, params):
    obj = fn(*deepcopy(params[0]))
    out = [None]
    if n == 1912:
        prices = {(x, y): p for x, y, p in params[0][1]}
        rented = set()
    if n == 1993:
        parent = params[0][0]
        owner = {}

        def ancestors(x):
            while parent[x] != -1:
                x = parent[x]
                yield x

    for op, row in zip(ops[1:], params[1:], strict=True):
        value = getattr(obj, op)(*row)
        want = None
        if n == 1912:
            if op == "rent":
                rented.add(tuple(row))
            if op == "drop":
                rented.remove(tuple(row))
            if op == "search":
                want = [
                    x
                    for p, x in sorted(
                        (p, x)
                        for (x, y), p in prices.items()
                        if y == row[0] and (x, y) not in rented
                    )[:5]
                ]
            if op == "report":
                want = [
                    [x, y]
                    for p, x, y in sorted((prices[x, y], x, y) for x, y in rented)[:5]
                ]
        else:
            x, u = row
            if op == "lock":
                want = x not in owner
                if want:
                    owner[x] = u
            if op == "unlock":
                want = owner.get(x) == u
                if want:
                    del owner[x]
            if op == "upgrade":
                remove = [v for v in owner if x in ancestors(v)]
                want = (
                    bool(remove)
                    and x not in owner
                    and not set(ancestors(x)).intersection(owner)
                )
                if want:
                    for v in remove:
                        del owner[v]
                    owner[x] = u
        t.assertEqual(value, want, (op, row))
        out.append(value)
    return out


def decimal_splits(s):
    @lru_cache(None)
    def ways(i, prev):
        if i == len(s):
            return 1
        if s[i] == "0":
            return 0
        return sum(
            ways(j, int(s[i:j]))
            for j in range(i + 1, len(s) + 1)
            if int(s[i:j]) >= prev
        )

    return ways(0, 1)


def odd_pal(s):
    sub = [
        (i, j, j - i)
        for i, j in combinations(range(len(s) + 1), 2)
        if (j - i) % 2 and s[i:j] == s[i:j][::-1]
    ]
    return max(a * b for i, j, a in sub for x, y, b in sub if j <= x)


def subpath(paths):
    common = None
    for row in paths:
        pieces = set(map(tuple, segments(row)))
        common = pieces if common is None else common & pieces
    return max(map(len, common), default=0)


def game(s):
    m = len(s) // 2

    @lru_cache(None)
    def play(left, right, diff, alice):
        if not left + right:
            return diff != 0
        outcomes = []
        for x in range(10):
            if left:
                outcomes.append(play(left - 1, right, diff + x, not alice))
            if right:
                outcomes.append(play(left, right - 1, diff - x, not alice))
        return any(outcomes) if alice else all(outcomes)

    x, y = s[:m], s[m:]
    return play(
        x.count("?"),
        y.count("?"),
        sum(map(int, x.replace("?", "0"))) - sum(map(int, y.replace("?", "0"))),
        True,
    )


@lru_cache(None)
def smallest_product(p):
    assert 1 <= p <= 3
    length = (1 << p) - 1
    width = 1 << (p - 1)
    places = list(combinations(range(length), width))
    best = math.factorial(length)
    for rows in product(places, repeat=p - 1):
        data = [int(j < width) for j in range(length)]
        for i, row in enumerate(rows, 1):
            for k in row:
                data[k] += 1 << i
        if all(data):
            best = min(best, math.prod(data))
    return best


def check(t, n, fn, args, expected, public):
    a, *more = args
    b = more[0] if more else None
    c = more[1] if len(more) > 1 else None
    if n in (1912, 1993):
        result = design(t, n, fn, a, b)
        if expected is not None:
            t.assertEqual(result, expected)
        return
    got = fn(*deepcopy(args))
    if n == 1901:
        i, j = got
        t.assertTrue(0 <= i < len(a) and 0 <= j < len(a[0]))
        t.assertTrue(
            all(
                a[i][j] > a[i + x][j + y]
                for x, y in DIRS
                if 0 <= i + x < len(a) and 0 <= j + y < len(a[0])
            )
        )
        return
    if public and expected is not None:
        if n == 1992:
            t.assertCountEqual(got, expected)
        else:
            t.assertEqual(got, expected)
        return
    if n == 1903:
        want = max((s for s in segments(a) if int(s) % 2), key=int, default="")
    elif n == 1904:

        def minute(s):
            return int(s[:2]) * 60 + int(s[3:])

        x, y = minute(a), minute(b)
        want = sum(x <= i and i + 15 <= y + 1440 * (x > y) for i in range(0, 2880, 15))
    elif n == 1905:

        def groups(matrix):
            return list(
                map(
                    set,
                    blocks(
                        [
                            (i, j)
                            for i, row in enumerate(matrix)
                            for j, x in enumerate(row)
                            if x
                        ]
                    ),
                )
            )

        want = sum(any(z <= x for x in groups(a)) for z in groups(b))
    elif n == 1906:
        want = [
            min(
                (abs(x - y) for x, y in combinations(a[l : r + 1], 2) if x != y),
                default=-1,
            )
            for l, r in b
        ]
    elif n == 1909:
        want = any(
            v == sorted(set(v)) for v in (a[:i] + a[i + 1 :] for i in range(len(a)))
        )
    elif n == 1910:
        want = a
        while b in want:
            want = want.replace(b, "", 1)
    elif n == 1911:
        want = max(sum(v[::2]) - sum(v[1::2]) for v in subsets(a))
    elif n == 1913:
        want = max(w * x - y * z for w, x, y, z in permutations(a, 4))
    elif n == 1914:
        want = deepcopy(a)
        m, h = len(a), len(a[0])
        for _ in range(b):
            nxt = deepcopy(want)
            for i, row in enumerate(want):
                for j, v in enumerate(row):
                    d = min(i, j, m - 1 - i, h - 1 - j)
                    if j == d and i < m - 1 - d:
                        nxt[i + 1][j] = v
                    elif i == m - 1 - d and j < h - 1 - d:
                        nxt[i][j + 1] = v
                    elif j == h - 1 - d and i > d:
                        nxt[i - 1][j] = v
                    else:
                        nxt[i][j - 1] = v
            want = nxt
    elif n == 1915:
        want = sum(sum(c % 2 for c in Counter(v).values()) <= 1 for v in segments(a))
    elif n == 1916:
        want = sum(
            all(p.index(a[i]) < p.index(i) for i in range(1, len(a)))
            for p in permutations(range(len(a)))
        )
    elif n == 1920:
        want = [a[x] for x in a]
    elif n == 1921:
        times = sorted(Fraction(x, y) for x, y in zip(a, b))
        want = next((i for i, v in enumerate(times) if v <= i), len(a))
    elif n == 1922:
        want = sum(
            1 for _ in product(*[("2357" if i % 2 else "02468") for i in range(a)])
        )
    elif n == 1923:
        want = subpath(b)
    elif n == 1925:
        want = sum(
            x * x + y * y == z * z
            for x in range(1, a + 1)
            for y in range(1, a + 1)
            for z in range(1, a + 1)
        )
    elif n == 1926:
        q = [
            (i, j)
            for i, row in enumerate(a)
            for j, x in enumerate(row)
            if x == "."
            and [i, j] != b
            and (i in (0, len(a) - 1) or j in (0, len(row) - 1))
        ]
        dist = dict.fromkeys(q, 0)
        for i, j in q:
            for dx, dy in DIRS:
                x, y = i + dx, j + dy
                if (
                    0 <= x < len(a)
                    and 0 <= y < len(a[0])
                    and a[x][y] == "."
                    and (x, y) not in dist
                ):
                    q.append((x, y))
                    dist[x, y] = dist[i, j] + 1
        want = dist.get(tuple(b), -1)
    elif n == 1927:
        want = game(a)
    elif n == 1928:
        dp = [[math.inf] * len(c) for _ in range(a + 1)]
        dp[0][0] = c[0]
        for time in range(1, a + 1):
            for x, y, d in b:
                if time >= d:
                    dp[time][x] = min(dp[time][x], dp[time - d][y] + c[x])
                    dp[time][y] = min(dp[time][y], dp[time - d][x] + c[y])
        want = min(row[-1] for row in dp)
        if math.isinf(want):
            want = -1
    elif n == 1929:
        want = a * 2
    elif n == 1930:
        want = len({p for p in combinations(a, 3) if p == p[::-1]})
    elif n == 1931:
        want = sum(
            all(
                (i < b or p[i] != p[i - b]) and (i % b == 0 or p[i] != p[i - 1])
                for i in range(a * b)
            )
            for p in product(range(3), repeat=a * b)
        )
    elif n == 1935:
        want = sum(all(x not in w for x in b) for w in a.split())
    elif n == 1936:
        pos = want = 0
        for v in a:
            while pos + b < v:
                want += 1
                pos += b
            pos = v
    elif n == 1937:
        want = max(
            sum(row[x] for row, x in zip(a, p))
            - sum(abs(x - y) for x, y in zip(p, p[1:]))
            for p in product(range(len(a[0])), repeat=len(a))
        )
    elif n == 1938:
        want = []
        for i, v in b:
            values = []
            while i != -1:
                values.append(i ^ v)
                i = a[i]
            want.append(max(values))
    elif n == 1941:
        want = all(a.count(x) == a.count(a[0]) for x in a)
    elif n == 1942:
        chairs = [0] * len(a)
        for start, end in sorted(a):
            seat = next(i for i, x in enumerate(chairs) if x <= start)
            if start == a[b][0]:
                want = seat
                break
            chairs[seat] = end
    elif n == 1943:
        want = []
        prev = set()
        for i in range(1, max(v for u, v, z in a)):
            curr = {z for u, v, z in a if u <= i < v}
            if curr:
                if curr == prev:
                    want[-1][1] += 1
                else:
                    want.append([i, i + 1, sum(curr)])
            prev = curr
    elif n == 1944:
        want = [
            sum(
                max(a[i + 1 : j], default=0) < min(a[i], a[j])
                for j in range(i + 1, len(a))
            )
            for i in range(len(a))
        ]
    elif n == 1945:
        s = "".join(str(ord(x) - 96) for x in a)
        for _ in range(b):
            s = str(sum(map(int, s)))
        want = int(s)
    elif n == 1947:
        want = max(
            sum(x == y for u, v in zip(a, q) for x, y in zip(u, v))
            for q in permutations(b)
        )
    elif n == 1952:
        want = sum(a % k == 0 for k in range(1, a + 1)) == 3
    elif n == 1953:

        @lru_cache(None)
        def weeks(row, last):
            return max(
                (
                    1 + weeks(row[:i] + (x - 1,) + row[i + 1 :], i)
                    for i, x in enumerate(row)
                    if x and i != last
                ),
                default=0,
            )

        want = weeks(tuple(a), -1)
    elif n == 1954:
        r = 0
        while sum(abs(i) + abs(j) for i, j in product(range(-r, r + 1), repeat=2)) < a:
            r += 1
        want = 8 * r
    elif n == 1955:
        want = sum(v == tuple(sorted(v)) and set(v) == {0, 1, 2} for v in subsets(a))
    elif n == 1958:
        color = args[-1]
        opp = "B" if color == "W" else "W"
        want = False
        for i, j in product(range(8), repeat=2):
            if a[i][j] != color:
                continue
            dx, dy = i - b, j - c
            d = max(abs(dx), abs(dy))
            if d >= 2 and abs(dx) in (0, d) and abs(dy) in (0, d):
                if all(a[b + dx // d * k][c + dy // d * k] == opp for k in range(1, d)):
                    want = True
    elif n == 1959:

        def waste(row):
            cuts = (0,) + row + (len(a),)
            return sum((j - i) * max(a[i:j]) for i, j in zip(cuts, cuts[1:])) - sum(a)

        want = min(waste(v) for v in subsets(range(1, len(a))) if len(v) <= b)
    elif n == 1960:
        want = odd_pal(a)
    elif n == 1961:
        want = any("".join(b[:i]) == a for i in range(1, len(b) + 1))
    elif n == 1962:

        @lru_cache(None)
        def best(p, k):
            if not k:
                return sum(p)
            return min(
                best(p[:i] + ((x + 1) // 2,) + p[i + 1 :], k - 1)
                for i, x in enumerate(p)
            )

        want = best(tuple(a), b)
    elif n == 1963:

        def ok(s):
            while "[]" in s:
                s = s.replace("[]", "")
            return not s

        want = min(
            sum(x != y for x, y in zip(s, a)) // 2
            for s in map("".join, product("[]", repeat=len(a)))
            if ok(s)
        )
    elif n == 1964:
        want = [
            max(len(v) + 1 for v in subsets(a[:i]) if sorted((*v, x)) == [*v, x])
            for i, x in enumerate(a)
        ]
    elif n == 1967:
        want = sum(v in set(segments(b)) for v in a)
    elif n == 1969:
        want = smallest_product(a)
    elif n == 1970:
        want = 0
        land = set(product(range(1, a + 1), range(1, b + 1)))
        for i, cell in enumerate(c, 1):
            land.remove(tuple(cell))
            if any({1, a}.issubset({x for x, y in sub}) for sub in blocks(land)):
                want = i
    elif n == 1971:
        reached = {c}
        for i in range(a):
            for x, y in b:
                if x in reached or y in reached:
                    reached.update([x, y])
        want = args[-1] in reached
    elif n == 1974:
        prev = 0
        want = 0
        for x in a:
            j = string.ascii_lowercase.index(x)
            want += 1 + min((j - prev) % 26, (prev - j) % 26)
            prev = j
    elif n == 1975:
        q = [tuple(chain.from_iterable(a))]
        size = len(a)
        pairs = [
            (i, j)
            for i, j in combinations(range(size**2), 2)
            if abs(i // size - j // size) + abs(i % size - j % size) == 1
        ]
        seen = set(q)
        for row in q:
            for i, j in pairs:
                nxt = list(row)
                nxt[i] *= -1
                nxt[j] *= -1
                if tuple(nxt) not in seen:
                    q.append(tuple(nxt))
                    seen.add(tuple(nxt))
        want = max(map(sum, q))
    elif n == 1976:
        adj = [[] for _ in range(a)]
        for x, y, d in b:
            adj[x].append((y, d))
            adj[y].append((x, d))

        def routes(u, seen):
            if u == a - 1:
                yield 0
                return
            for v, d in adj[u]:
                if v not in seen:
                    for rest in routes(v, seen | {v}):
                        yield d + rest

        dist = list(routes(0, {0}))
        want = dist.count(min(dist))
    elif n == 1977:
        want = decimal_splits(a)
    elif n == 1979:
        want = max(i for i in range(1, min(a) + 1) if min(a) % i == max(a) % i == 0)
    elif n == 1981:
        want = min(abs(sum(row) - b) for row in product(*a))
    elif n == 1984:
        want = min(max(v) - min(v) for v in combinations(a, b))
    elif n == 1985:
        want = str(sorted(map(int, a))[-b])
    elif n == 1986:

        @lru_cache(None)
        def sessions(row):
            if not row:
                return 0
            return 1 + min(
                sessions(tuple(row[j] for j in range(len(row)) if not mask >> j & 1))
                for mask in range(1, 1 << len(row), 2)
                if sum(x for i, x in enumerate(row) if mask >> i & 1) <= b
            )

        want = sessions(tuple(a))
    elif n == 1987:
        want = len({v for v in subsets(a) if v and (len(v) == 1 or v[0] == "1")})
    elif n == 1991:
        want = next((i for i in range(len(a)) if sum(a[:i]) == sum(a[i + 1 :])), -1)
    elif n == 1992:
        want = []
        for sub in blocks(
            [(i, j) for i, row in enumerate(a) for j, x in enumerate(row) if x]
        ):
            xs, ys = zip(*sub)
            want.append([min(xs), min(ys), max(xs), max(ys)])
        t.assertCountEqual(got, want)
        return
    elif n == 1994:

        def good(v):
            x = math.prod(v)
            return x > 1 and all(
                x % (p * p) for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
            )

        want = sum(good(v) for v in subsets(a))
    elif n == 1995:
        want = sum(x + y + z == w for x, y, z, w in combinations(a, 4))
    elif n == 1996:
        want = sum(any(u > x and v > y for u, v in a) for x, y in a)
    elif n == 1997:
        count = [0] * len(a)
        i = want = 0
        while i < len(a) - 1:
            count[i] += 1
            i = a[i] if count[i] % 2 else i + 1
            want += 1
    elif n == 1998:
        q = [tuple(a)]
        seen = set(q)
        for row in q:
            for i, j in combinations(range(len(a)), 2):
                if math.gcd(row[i], row[j]) > 1:
                    nxt = list(row)
                    nxt[i], nxt[j] = nxt[j], nxt[i]
                    if tuple(nxt) not in seen:
                        seen.add(tuple(nxt))
                        q.append(tuple(nxt))
        want = tuple(sorted(a)) in seen
    else:
        raise AssertionError(n)
    t.assertEqual(got, want, args)


def generate(n):
    r = random.Random(90000 + n)
    ri = r.randint

    def nums(k, lo=1, hi=12):
        return [ri(lo, hi) for _ in range(k)]

    def word(k, abc="abc"):
        return "".join(r.choices(abc, k=k))

    for _ in range(80):
        size = ri(4, 9)
        m, h = ri(1, 5), ri(1, 5)
        a = nums(size)
        if n == 1901:
            grid = [[2 * ri(1, 5) + (i + j) % 2 for j in range(h)] for i in range(m)]
            yield [grid]
        elif n == 1903:
            yield [str(ri(1, 9)) + word(size, string.digits)]
        elif n == 1904:
            yield [f"{x // 60:02d}:{x % 60:02d}" for x in r.sample(range(1440), 2)]
        elif n == 1905:
            yield [[[*nums(h, 0, 1)] for i in range(m)] for _ in range(2)]
        elif n == 1906:
            yield [nums(size, 1, 100), [sorted(r.sample(range(size), 2)) for _ in a]]
        elif n == 1909:
            yield [a if ri(0, 1) else sorted(a)]
        elif n == 1910:
            yield [word(size * 2, "ab"), word(m, "ab")]
        elif n == 1911:
            yield [a]
        elif n == 1912:
            entries = [[i, j, ri(1, 6)] for i in range(size) for j in range(1, m + 1)]
            ops = ["MovieRentingSystem"]
            ps = [[size, entries]]
            free = {(i, j) for i, j, p in entries}
            taken = set()
            for j in range(65):
                typ = ri(0, 3)
                if typ == 0 and free:
                    pair = r.choice(sorted(free))
                    free.remove(pair)
                    taken.add(pair)
                    ops.append("rent")
                    ps.append(list(pair))
                elif typ == 1 and taken:
                    pair = r.choice(sorted(taken))
                    taken.remove(pair)
                    free.add(pair)
                    ops.append("drop")
                    ps.append(list(pair))
                elif typ == 2:
                    ops.append("report")
                    ps.append([])
                else:
                    ops.append("search")
                    ps.append([ri(1, m + 1)])
            yield [ops, ps]
        elif n == 1913:
            yield [a]
        elif n == 1914:
            yield [[nums(h * 2) for i in range(m * 2)], ri(1, 20)]
        elif n == 1915:
            yield [word(size * 2, "abcdefghij")]
        elif n == 1916:
            yield [[-1] + [ri(0, i - 1) for i in range(1, min(size, 7))]]
        elif n == 1920:
            yield [r.sample(range(size), size)]
        elif n == 1921:
            yield [a, nums(size)]
        elif n == 1922:
            yield [ri(1, 6)]
        elif n == 1923:
            paths = []
            for i in range(ri(2, 5)):
                row = [ri(0, size - 1)]
                for j in range(ri(0, 10)):
                    row.append((row[-1] + ri(1, size - 1)) % size)
                paths.append(row)
            yield [size, paths]
        elif n == 1925:
            yield [ri(1, 25)]
        elif n == 1926:
            maze = [list(word(h, "..+")) for _ in range(m)]
            i, j = ri(0, m - 1), ri(0, h - 1)
            maze[i][j] = "."
            yield [maze, [i, j]]
        elif n == 1927:
            yield [word(m * 2, "0129??")]
        elif n == 1928:
            yield [
                ri(1, 25),
                [r.sample(range(size), 2) + [ri(1, 6)] for _ in range(2 * size)],
                a,
            ]
        elif n == 1929:
            yield [a]
        elif n == 1930:
            yield [word(size)]
        elif n == 1931:
            height = ri(1, 4)
            yield [height, ri(1, 8 // height)]
        elif n == 1935:
            yield [
                " ".join(word(ri(1, 5)) for _ in a),
                "".join(r.sample("abc", ri(0, 3))),
            ]
        elif n == 1936:
            yield [sorted(r.sample(range(1, 90), size)), ri(1, 10)]
        elif n == 1937:
            yield [[nums(h) for i in range(m)]]
        elif n == 1938:
            p = r.sample(range(size), size)
            parent = [-1] * size
            for j in range(1, size):
                parent[p[j]] = r.choice(p[:j])
            yield [parent, [[ri(0, size - 1), ri(0, 200000)] for _ in a]]
        elif n == 1941:
            yield [word(size)]
        elif n == 1942:
            yield [
                [[x, x + ri(1, 15)] for x in r.sample(range(1, 50), size)],
                ri(0, size - 1),
            ]
        elif n == 1943:
            yield [
                [[x, x + ri(1, 8), p] for x, p in zip(a, r.sample(range(1, 15), size))]
            ]
        elif n == 1944:
            yield [r.sample(range(1, 32), size)]
        elif n == 1945:
            yield [word(size, string.ascii_lowercase), ri(1, 10)]
        elif n == 1947:
            yield [[nums(h, 0, 1) for i in range(m)] for _ in range(2)]
        elif n == 1952:
            yield [ri(1, 600)]
        elif n == 1953:
            yield [nums(ri(1, 4), 1, 4)]
        elif n == 1954:
            yield [ri(1, 3000)]
        elif n == 1955:
            yield [nums(size, 0, 2)]
        elif n == 1958:
            board = [list(word(8, "WB.")) for _ in range(8)]
            i, j = nums(2, 0, 7)
            board[i][j] = "."
            yield [board, i, j, r.choice("WB")]
        elif n == 1959:
            yield [a, ri(0, size - 1)]
        elif n == 1960:
            yield [word(size + 3, "ab")]
        elif n == 1961:
            ws = [word(m) for _ in range(h)]
            yield ["".join(ws[: ri(1, h)]) if ri(0, 1) else word(size), ws]
        elif n == 1962:
            yield [nums(m), ri(1, 6)]
        elif n == 1963:
            yield ["".join(r.sample("[]" * m, 2 * m))]
        elif n == 1964:
            yield [a]
        elif n == 1967:
            yield [[word(ri(1, m)) for _ in range(h)], word(size)]
        elif n == 1969:
            yield [ri(1, 3)]
        elif n == 1970:
            x, y = m + 1, h + 1
            cells = list(product(range(1, x + 1), range(1, y + 1)))
            r.shuffle(cells)
            yield [x, y, cells]
        elif n == 1971:
            yield [
                size,
                r.sample(list(combinations(range(size), 2)), ri(0, size)),
                *nums(2, 0, size - 1),
            ]
        elif n == 1974:
            yield [word(size, string.ascii_lowercase)]
        elif n == 1975:
            k = ri(2, 3)
            yield [[*([nums(k, -4, 4) for _ in range(k)])]]
        elif n == 1976:
            k = ri(2, 7)
            edges = {(i, i + 1) for i in range(k - 1)} | {
                tuple(sorted(r.sample(range(k), 2))) for i in a
            }
            yield [k, [[x, y, ri(1, 5)] for x, y in sorted(edges)]]
        elif n == 1977:
            yield [word(size + 5, "001123")]
        elif n == 1979:
            yield [a]
        elif n == 1981:
            yield [[nums(h, 1, 20) for _ in range(m)], ri(1, 100)]
        elif n == 1984:
            yield [a, ri(1, size)]
        elif n == 1985:
            yield [list(map(str, a)), ri(1, size)]
        elif n == 1986:
            row = nums(ri(1, 7), 1, 10)
            yield [row, ri(max(row), 15)]
        elif n == 1987:
            yield [word(size + 1, "01")]
        elif n == 1991:
            yield [nums(size, -5, 5)]
        elif n == 1992:
            grid = [[0] * size for _ in a]
            for i in range(0, size, 3):
                for j in range(0, size, 3):
                    if ri(0, 1):
                        u = ri(1, 2)
                        v = ri(1, 2)
                        for x in range(i, min(size, i + u)):
                            for y in range(j, min(size, j + v)):
                                grid[x][y] = 1
            yield [grid]
        elif n == 1993:
            p = [-1] + [ri(0, i - 1) for i in range(1, size)]
            yield [
                ["LockingTree"] + r.choices(["lock", "unlock", "upgrade"], k=70),
                [[p]] + [[ri(0, size - 1), ri(1, 4)] for _ in range(70)],
            ]
        elif n == 1994:
            yield [nums(size, 1, 30)]
        elif n == 1995:
            yield [a]
        elif n == 1996:
            yield [[nums(2, 1, 5) for _ in a]]
        elif n == 1997:
            yield [[ri(0, i) for i in range(size)]]
        elif n == 1998:
            yield [nums(ri(1, 6), 2, 30)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1901,
        1903,
        1904,
        1905,
        1906,
        1909,
        1910,
        1911,
        1912,
        1913,
        1914,
        1915,
        1916,
        1920,
        1921,
        1922,
        1923,
        1925,
        1926,
        1927,
        1928,
        1929,
        1930,
        1931,
        1935,
        1936,
        1937,
        1938,
        1941,
        1942,
        1943,
        1944,
        1945,
        1947,
        1952,
        1953,
        1954,
        1955,
        1958,
        1959,
        1960,
        1961,
        1962,
        1963,
        1964,
        1967,
        1969,
        1970,
        1971,
        1974,
        1975,
        1976,
        1977,
        1979,
        1981,
        1984,
        1985,
        1986,
        1987,
        1991,
        1992,
        1993,
        1994,
        1995,
        1996,
        1997,
        1998,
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
