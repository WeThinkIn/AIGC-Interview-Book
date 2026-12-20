"""Check CN examples and independent oracles for 1801 to 1900."""

import sys, unittest, random, math, re, heapq, string
from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations, product
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch

BATCH = Batch("nineteenth", dict())
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from operator import xor
from functools import reduce
from test_tenth import segments


def design(t, n, fn, ops, vals):
    obj = fn(*deepcopy(vals[0]))
    output = [None]
    if n == 1825:
        m, k = vals[0]
        q = []
    if n == 1845:
        free = set(range(1, vals[0][0] + 1))
    if n == 1865:
        a, b = deepcopy(vals[0])
    for op, row in zip(ops[1:], vals[1:], strict=True):
        val = getattr(obj, op)(*row)
        want = None
        if op == "addElement":
            q.append(row[0])
        if op == "calculateMKAverage":
            want = sum(sorted(q[-m:])[k:-k]) // (m - 2 * k) if len(q) >= m else -1
        if op == "reserve":
            want = min(free)
            free.remove(want)
        if op == "unreserve":
            free.add(row[0])
        if op == "add":
            b[row[0]] += row[1]
        if op == "count":
            want = sum(x + y == row[0] for x in a for y in b)
        t.assertEqual(val, want)
        output.append(val)
    return output


def split_dec(s):
    if len(s) < 2:
        return False
    for mask in range(1, 1 << (len(s) - 1)):
        seq = []
        start = 0
        for i in range(1, len(s)):
            if mask >> (i - 1) & 1:
                seq.append(int(s[start:i]))
                start = i
        seq.append(int(s[start:]))
        if all(x - y == 1 for x, y in zip(seq, seq[1:])):
            return True
    return False


def seats(n, a, b):
    @lru_cache(None)
    def play(row):
        games = []
        for i in range((len(row) + 1) // 2):
            pair = {row[i], row[-i - 1]}
            if pair == {a, b}:
                return {1}
            games.append(pair & {a, b} or pair)
        return {
            1 + x for winners in product(*games) for x in play(tuple(sorted(winners)))
        }

    rounds = play(tuple(range(1, n + 1)))
    return [min(rounds), max(rounds)]


def flips(s):
    def read(tokens):
        value = op = None
        for c in tokens:
            if c == ")":
                break
            if c in "&|":
                op = c
                continue
            right = read(tokens) if c == "(" else int(c)
            if op == "&":
                value &= right
            elif op == "|":
                value |= right
            else:
                value = right
        return value

    init = read(iter(s))
    inv = dict(zip("01&|", "10|&"))
    for subset in subsets([i for i, c in enumerate(s) if c in inv]):
        cand = list(s)
        for i in subset:
            cand[i] = inv[cand[i]]
        if read(iter(cand)) != init:
            return len(subset)


def mem(x, y):
    t = 1
    while max(x, y) >= t:
        if x >= y:
            x -= t
        else:
            y -= t
        t += 1
    return [t, x, y]


def check(t, n, fn, args, expected, public):
    a, *more = args
    b = more[0] if more else None
    c = more[1] if len(more) > 1 else None
    if n in (1825, 1845, 1865):
        got = design(t, n, fn, a, b)
        if expected is not None:
            t.assertEqual(got, expected)
        return
    got = fn(*deepcopy(args))
    if public and expected is not None:
        t.assertEqual(got, expected)
        return
    if n == 1801:
        sides = [[], []]
        for p, amount, kind in a:
            for _ in range(amount):
                other = sides[1 - kind]
                x = (max if kind else min)(other, default=None)
                if x is not None and (x >= p if kind else x <= p):
                    other.remove(x)
                else:
                    sides[kind].append(p)
        want = sum(map(len, sides))
    elif n == 1802:
        want = max(
            h
            for h in range(1, c + 1)
            if sum(max(h - abs(i - b), 1) for i in range(a)) <= c
        )
    elif n == 1803:
        want = sum(b <= x ^ y <= c for x, y in combinations(a, 2))
    elif n == 1806:
        p = list(range(a))
        want = 0
        while True:
            p = [p[i // 2] if i % 2 == 0 else p[(a + i - 1) // 2] for i in range(a)]
            want += 1
            if p == list(range(a)):
                break
    elif n == 1807:
        want = re.sub(r"\((.*?)\)", lambda m: dict(b).get(m[1], "?"), a)
    elif n == 1808:
        dp = [1]
        for i in range(1, a + 1):
            dp.append(max(j * dp[i - j] for j in range(1, i + 1)))
        want = dp[-1] % 1000000007
    elif n == 1812:
        want = ("abcdefgh".index(a[0]) - int(a[1])) % 2 == 0
    elif n == 1813:
        x, y = sorted((a.split(), b.split()), key=len)
        want = any(y[:i] + y[i + len(y) - len(x) :] == x for i in range(len(x) + 1))
    elif n == 1814:
        want = sum(
            x + int(str(y)[::-1]) == y + int(str(x)[::-1])
            for x, y in combinations(a, 2)
        )
    elif n == 1815:

        @lru_cache(None)
        def best(mask):
            served = sum(x for i, x in enumerate(b) if mask >> i & 1)
            return max(
                (
                    (served % a == 0) + best(mask | 1 << i)
                    for i in range(len(b))
                    if not mask >> i & 1
                ),
                default=0,
            )

        want = best(0)
    elif n == 1816:
        want = " ".join(a.split()[:b])
    elif n == 1817:
        users = {u: sum(i == u for i, _ in set(map(tuple, a))) for u, _ in a}
        want = [list(users.values()).count(i + 1) for i in range(b)]
    elif n == 1818:
        want = min(
            sum(abs((v if k == i else x) - y) for k, (x, y) in enumerate(zip(a, b)))
            for i in range(len(a))
            for v in a
        )
    elif n == 1819:
        want = len({math.gcd(*v) for v in subsets(a) if v})
    elif n == 1822:
        v = math.prod(a)
        want = (v > 0) - (v < 0)
    elif n == 1823:
        p = list(range(1, a + 1))
        i = 0
        while len(p) > 1:
            i = (i + b - 1) % len(p)
            p.pop(i)
        want = p[0]
    elif n == 1824:
        q = [(0, 2, 0)]
        seen = set()
        while q:
            d, lane, i = heapq.heappop(q)
            if (lane, i) in seen:
                continue
            seen.add((lane, i))
            if i + 1 == len(a):
                want = d
                break
            if a[i + 1] != lane:
                heapq.heappush(q, (d, lane, i + 1))
            for x in (1, 2, 3):
                if x not in (lane, a[i]):
                    heapq.heappush(q, (d + 1, x, i))
    elif n == 1827:
        want = sum(
            max(x + i - j for j, x in enumerate(a[: i + 1])) - v
            for i, v in enumerate(a)
        )
    elif n == 1828:
        want = [sum(math.hypot(x - u, y - v) <= r for x, y in a) for u, v, r in b]
    elif n == 1829:
        want = [
            max(range(2**b), key=lambda k: reduce(xor, a[:i], k))
            for i in range(len(a), 0, -1)
        ]
    elif n == 1830:
        want = sorted(set(permutations(a))).index(tuple(a))
    elif n == 1832:
        want = all(x in a for x in string.ascii_lowercase)
    elif n == 1833:
        want = max(len(v) for v in subsets(a) if sum(v) <= b)
    elif n == 1834:
        remaining = set(range(len(a)))
        now = 0
        want = []
        while remaining:
            now = max(now, min(a[i][0] for i in remaining))
            j = min(
                (i for i in remaining if a[i][0] <= now), key=lambda i: (a[i][1], i)
            )
            remaining.remove(j)
            want.append(j)
            now += a[j][1]
    elif n == 1835:
        want = reduce(xor, (x & y for x in a for y in b))
    elif n == 1837:
        want = sum(a // (b**i) % b for i in range(10))
    elif n == 1838:
        want = max(len(v) for v in subsets(a) if v and max(v) * len(v) - sum(v) <= b)
    elif n == 1840:
        want = max(
            min(h + abs(x - i) for i, h in b + [[1, 0]]) for x in range(1, a + 1)
        )
    elif n == 1844:
        want = "".join(
            c
            if i % 2 == 0
            else string.ascii_lowercase[string.ascii_lowercase.index(a[i - 1]) + int(c)]
            for i, c in enumerate(a)
        )
    elif n == 1846:

        def peak(row):
            h = 0
            for x in row:
                h = min(x, h + 1)
            return h

        want = max(peak(p) for p in permutations(a))
    elif n == 1847:
        want = [
            min((x for x, v in a if v >= m), key=lambda x: (abs(x - p), x), default=-1)
            for p, m in b
        ]
    elif n == 1849:
        want = split_dec(a)
    elif n == 1850:
        arr = sorted(set(permutations(a)))
        goal = arr[arr.index(tuple(a)) + b]
        row = list(a)
        want = 0
        for x in goal:
            j = row.index(x)
            row.pop(j)
            want += j
    elif n == 1851:
        want = [min((r - l + 1 for l, r in a if l <= x <= r), default=-1) for x in b]
    elif n == 1854:
        want = max(range(1950, 2051), key=lambda y: sum(u <= y < v for u, v in a))
    elif n == 1855:
        want = max(
            [0]
            + [
                j - i
                for i, x in enumerate(a)
                for j, y in enumerate(b)
                if i <= j and x <= y
            ]
        )
    elif n == 1856:
        want = max(sum(p) * min(p) for p in segments(a)) % 1000000007
    elif n == 1857:
        want = 0
        q = [(i,) for i in range(len(a))]
        for path in q:
            if len(set(path)) != len(path):
                want = -1
                break
            want = max(want, max(Counter(a[x] for x in path).values()))
            q.extend(path + (y,) for x, y in b if x == path[-1])
    elif n == 1859:
        want = " ".join(x[:-1] for x in sorted(a.split(), key=lambda w: w[-1]))
    elif n == 1860:
        want = mem(a, b)
    elif n == 1861:
        want = [list(row) for row in zip(*a[::-1])]
        for _ in range(len(want)):
            for i in range(len(want) - 1):
                for j, x in enumerate(want[i]):
                    if x == "#" and want[i + 1][j] == ".":
                        want[i][j], want[i + 1][j] = ".", "#"
    elif n == 1862:
        want = sum(x // y for x in a for y in a)
    elif n == 1863:
        want = sum(reduce(xor, v, 0) for v in subsets(a))
    elif n == 1864:
        candidates = [(w * len(a))[: len(a)] for w in ("10", "01")]
        want = min(
            (
                sum(x != y for x, y in zip(v, a)) // 2
                for v in candidates
                if sorted(a) == sorted(v)
            ),
            default=-1,
        )
    elif n == 1866:
        want = sum(
            sum(x == max(p[: i + 1]) for i, x in enumerate(p)) == b
            for p in permutations(range(a))
        )
    elif n == 1869:
        want = max(map(len, a.split("0"))) > max(map(len, a.split("1")))
    elif n == 1870:

        def hours(s):
            return sum(math.ceil(Fraction(x, s)) for x in a[:-1]) + Fraction(a[-1], s)

        want = next((s for s in range(1, 151) if hours(s) <= Fraction(str(b))), -1)
    elif n == 1872:

        @lru_cache(None)
        def stone(state):
            if len(state) == 1:
                return 0
            return max(
                sum(state[:i]) - stone((sum(state[:i]),) + state[i:])
                for i in range(2, len(state) + 1)
            )

        want = stone(tuple(a))
    elif n == 1876:
        want = sum(len(set(a[i : i + 3])) == 3 for i in range(len(a) - 2))
    elif n == 1877:

        def pair(row):
            if not row:
                return 0
            return min(
                max(row[0] + x, pair(row[1:i] + row[i + 1 :]))
                for i, x in enumerate(row)
                if i
            )

        want = pair(a)
    elif n == 1878:
        vals = set()
        for i in range(len(a)):
            for j in range(len(a[0])):
                for radius in range(1 + min(i, j, len(a) - 1 - i, len(a[0]) - 1 - j)):
                    vals.add(
                        sum(
                            v
                            for u, row in enumerate(a)
                            for k, v in enumerate(row)
                            if abs(u - i) + abs(k - j) == radius
                        )
                    )
        want = sorted(vals, reverse=True)[:3]
    elif n == 1879:
        want = min(sum(x ^ y for x, y in zip(a, p)) for p in permutations(b))
    elif n == 1880:

        def number(s):
            return int("".join(str(string.ascii_lowercase.index(x)) for x in s))

        want = number(a) + number(b) == number(c)
    elif n == 1881:
        want = str(
            max(
                int(a[:i] + str(b) + a[i:]) for i in range(int(a[0] == "-"), len(a) + 1)
            )
        )
    elif n == 1882:
        free = [0] * len(a)
        now = 0
        want = []
        for i, d in enumerate(b):
            now = max(i, now, min(free))
            j = min(
                (j for j, v in enumerate(free) if v <= now), key=lambda x: (a[x], x)
            )
            want.append(j)
            free[j] = now + d
    elif n == 1883:

        def arrive(skip):
            now = 0
            for i, x in enumerate(a):
                now += Fraction(x, b)
                if i < len(a) - 1 and i not in skip:
                    now = math.ceil(now)
            return now

        want = next(
            (len(sub) for sub in subsets(range(len(a) - 1)) if arrive(sub) <= c), -1
        )
    elif n == 1884:
        dp = [0]
        for i in range(1, a + 1):
            dp.append(1 + min(max(j - 1, dp[i - j]) for j in range(1, i + 1)))
        want = dp[-1]
    elif n == 1886:
        m = len(a)
        want = any(
            all(
                a[i][j] == b[loc(i, j)[0]][loc(i, j)[1]]
                for i in range(m)
                for j in range(m)
            )
            for loc in (
                lambda i, j: (i, j),
                lambda i, j: (j, m - 1 - i),
                lambda i, j: (m - i - 1, m - 1 - j),
                lambda i, j: (m - 1 - j, i),
            )
        )
    elif n == 1887:
        row = a.copy()
        want = 0
        while min(row) != max(row):
            key = max(row)
            row[row.index(key)] = max(x for x in row if x != key)
            want += 1
    elif n == 1888:
        want = min(
            sum(x != y for x, y in zip(a[i:] + a[:i], w * len(a)))
            for i in range(len(a))
            for w in ("01", "10")
        )
    elif n == 1889:
        want = min(
            (
                sum(min(y - x for y in sizes if y >= x) for x in a)
                for sizes in b
                if max(sizes) >= max(a)
            ),
            default=-1,
        )
    elif n == 1893:
        want = all(any(l <= x <= r for l, r in a) for x in range(b, c + 1))
    elif n == 1894:
        want = 0
        while b >= a[want]:
            b -= a[want]
            want = (want + 1) % len(a)
    elif n == 1895:

        def magic(shape):
            all_sums = list(map(sum, shape)) + list(map(sum, zip(*shape)))
            all_sums.extend(
                [
                    sum(row[i] for i, row in enumerate(shape)),
                    sum(row[-1 - i] for i, row in enumerate(shape)),
                ]
            )
            return len(set(all_sums)) == 1

        want = max(
            k
            for k in range(1, min(len(a), len(a[0])) + 1)
            for i in range(len(a) - k + 1)
            for j in range(len(a[0]) - k + 1)
            if magic([row[j : j + k] for row in a[i : i + k]])
        )
    elif n == 1896:
        want = flips(a)
    elif n == 1897:
        want = all("".join(a).count(x) % len(a) == 0 for x in set("".join(a)))
    elif n == 1898:

        def ok(k):
            it = iter(x for i, x in enumerate(a) if i not in c[:k])
            return all(x in it for x in b)

        want = max(k for k in range(len(c) + 1) if ok(k))
    elif n == 1899:
        want = any(v and list(map(max, zip(*v))) == b for v in subsets(a))
    elif n == 1900:
        want = seats(a, b, c)
    else:
        raise AssertionError(n)
    t.assertEqual(got, want, args)


def generate(n):
    r = random.Random(70000 + n)
    ri = r.randint

    def nums(k, lo=1, hi=12):
        return [ri(lo, hi) for _ in range(k)]

    def word(k, abc="abc"):
        return "".join(r.choices(abc, k=k))

    def expr(depth):
        if depth < 1 or ri(0, 4) == 0:
            return r.choice("01")
        s = expr(depth - 1) + r.choice("&|") + expr(depth - 1)
        return "(" + s + ")" if ri(0, 1) else s

    for _ in range(80):
        size = ri(3, 9)
        m, h = ri(1, 5), ri(1, 5)
        a = nums(size)
        if n == 1801:
            yield [[[x, y, ri(0, 1)] for x, y in zip(a, nums(size))]]
        elif n == 1802:
            yield [size, ri(0, size - 1), ri(size, 40)]
        elif n == 1803:
            yield [nums(size, 1, 20000), *sorted(nums(2, 1, 20000))]
        elif n == 1806:
            yield [2 * ri(1, 70)]
        elif n == 1807:
            yield [
                "".join(r.choices(["a", "(b)", "d", "(xyz)", "(c)"], k=size)),
                [["b", word(h)], ["c", word(m)]],
            ]
        elif n == 1808:
            yield [ri(1, 80)]
        elif n == 1812:
            yield [r.choice("abcdefgh") + str(ri(1, 8))]
        elif n == 1813:
            yield [" ".join(word(ri(1, 7), "ab")), " ".join(word(ri(1, 7), "ab"))]
        elif n == 1814:
            yield [nums(size, 0, 200)]
        elif n == 1815:
            yield [ri(1, 9), nums(size, 1, 50)]
        elif n == 1816:
            yield [" ".join(word(size)), ri(1, size)]
        elif n == 1817:
            yield [[[ri(0, 5), x] for x in a], size]
        elif n == 1818:
            yield [a, nums(size)]
        elif n == 1819:
            yield [nums(size, 1, 100)]
        elif n == 1822:
            yield [nums(size, -5, 5)]
        elif n == 1823:
            yield [size, ri(1, size)]
        elif n == 1824:
            yield [[0] + nums(size, 0, 3) + [0]]
        elif n == 1825:
            ops = ["MKAverage"]
            ps = [[size, ri(1, (size - 1) // 2)]]
            for i in range(35):
                if ri(0, 1):
                    ops.append("addElement")
                    ps.append([r.choice([1, 100000, ri(1, 40)])])
                else:
                    ops.append("calculateMKAverage")
                    ps.append([])
            yield [ops, ps]
        elif n == 1827:
            yield [a]
        elif n == 1828:
            yield [[nums(2, 0, 20) for _ in a], [nums(3) for _ in a]]
        elif n == 1829:
            yield [sorted(nums(size, 0, 2**h - 1)), h]
        elif n == 1830:
            yield [word(ri(1, 7), "abcz")]
        elif n == 1832:
            yield [
                word(size * 8, string.ascii_lowercase)
                + (string.ascii_lowercase if ri(0, 1) else "")
            ]
        elif n == 1833:
            yield [a, ri(1, sum(a) + 1)]
        elif n == 1834:
            yield [[[x, y] for x, y in zip(a, nums(size))]]
        elif n == 1835:
            yield [a, nums(m)]
        elif n == 1837:
            yield [ri(1, 100), ri(2, 10)]
        elif n == 1838:
            yield [a, ri(1, 12)]
        elif n == 1840:
            yield [
                size,
                [
                    [x, ri(0, size)]
                    for x in r.sample(range(2, size + 1), ri(0, size - 1))
                ],
            ]
        elif n == 1844:
            yield [
                "".join(word(1) + word(1, string.digits) for _ in a) + word(ri(0, 1))
            ]
        elif n == 1845:
            ops = ["SeatManager"]
            ps = [[size]]
            free = set(range(1, size + 1))
            for i in range(40):
                if free and (len(free) == size or ri(0, 1)):
                    free.remove(min(free))
                    ops.append("reserve")
                    ps.append([])
                else:
                    v = r.choice(sorted(set(range(1, size + 1)) - free))
                    free.add(v)
                    ops.append("unreserve")
                    ps.append([v])
            yield [ops, ps]
        elif n == 1846:
            yield [a[:6]]
        elif n == 1847:
            yield [
                [[x, y] for x, y in zip(r.sample(range(1, 28), size), a)],
                [[ri(1, 28), ri(1, 14)] for _ in a],
            ]
        elif n == 1849:
            base = ri(1, 201)
            yield [
                word(size, "0123456789")
                if ri(0, 1)
                else str(base) + "0" * ri(0, 3) + str(base - 1)
            ]
        elif n == 1850:
            s = "01" + word(ri(0, 5), "01234")
            bigger = [w for w in sorted(set(permutations(s))) if w > tuple(s)]
            yield [s, ri(1, len(bigger))]
        elif n == 1851:
            yield [[[x, x + ri(0, 7)] for x in a], nums(size, 1, 20)]
        elif n == 1854:
            yield [[sorted(r.sample(range(1950, 2051), 2)) for _ in a]]
        elif n == 1855:
            yield [sorted(a, reverse=True), sorted(nums(h + 4), reverse=True)]
        elif n == 1856:
            yield [a]
        elif n == 1857:
            yield [word(size), [nums(2, 0, size - 1) for _ in range(ri(0, 12))]]
        elif n == 1859:
            row = [word(ri(1, 4)) + str(i + 1) for i in range(size)]
            r.shuffle(row)
            yield [" ".join(row)]
        elif n == 1860:
            yield nums(2, 0, 10**5)
        elif n == 1861:
            yield [[list(word(size, "*#.")) for i in range(m)]]
        elif n == 1862:
            yield [a]
        elif n == 1863:
            yield [a]
        elif n == 1864:
            yield [word(size, "01")]
        elif n == 1865:
            ops = ["FindSumPairs"]
            ps = [[a, nums(m)]]
            for i in range(28):
                if ri(0, 1):
                    ops.append("add")
                    ps.append([ri(0, m - 1), ri(1, 6)])
                else:
                    ops.append("count")
                    ps.append([ri(1, 30)])
            yield [ops, ps]
        elif n == 1866:
            length = ri(1, 7)
            yield [length, ri(1, length)]
        elif n == 1869:
            yield [word(size, "01")]
        elif n == 1870:
            yield [a, ri(10, 15 * size) / 10]
        elif n == 1872:
            yield [nums(size, -10, 10)]
        elif n == 1876:
            yield [word(size)]
        elif n == 1877:
            yield [nums(ri(1, 4) * 2)]
        elif n == 1878:
            yield [[nums(h + 3) for _ in range(m + 3)]]
        elif n == 1879:
            yield [nums(m + 1), nums(m + 1)]
        elif n == 1880:
            yield [word(ri(1, 3)) for _ in range(3)]
        elif n == 1881:
            yield [r.choice(["-", ""]) + word(size, "123456789"), ri(1, 9)]
        elif n == 1882:
            yield [nums(m), nums(2 * size)]
        elif n == 1883:
            yield [a, ri(1, 10), ri(1, 25)]
        elif n == 1884:
            yield [ri(1, 125)]
        elif n == 1886:
            mat = [nums(m, 0, 1) for _ in range(m)]
            target = mat if ri(0, 1) else [nums(m, 0, 1) for _ in range(m)]
            for _ in range(h):
                target = [list(row) for row in zip(*target[::-1])]
            yield [mat, target]
        elif n == 1887:
            yield [a]
        elif n == 1888:
            yield [word(size, "01")]
        elif n == 1889:
            yield [a, [r.sample(range(1, 18), ri(1, h)) for _ in range(m)]]
        elif n == 1893:
            yield [[sorted(nums(2)) for i in a], *sorted(nums(2))]
        elif n == 1894:
            yield [a, ri(1, 600)]
        elif n == 1895:
            yield [[nums(h, 1, 3) for _ in range(m)]]
        elif n == 1896:
            yield [expr(3)]
        elif n == 1897:
            yield [[word(ri(1, 5)) for _ in range(m)]]
        elif n == 1898:
            s = word(size)
            p = "".join(s[i] for i in sorted(r.sample(range(size), ri(1, size))))
            yield [s, p, r.sample(range(size), ri(0, size - 1))]
        elif n == 1899:
            yield [[nums(3, 1, 4) for _ in a], nums(3, 1, 4)]
        elif n == 1900:
            length = ri(2, 13)
            yield [length, *sorted(r.sample(range(1, length + 1), 2))]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1801,
        1802,
        1803,
        1806,
        1807,
        1808,
        1812,
        1813,
        1814,
        1815,
        1816,
        1817,
        1818,
        1819,
        1822,
        1823,
        1824,
        1825,
        1827,
        1828,
        1829,
        1830,
        1832,
        1833,
        1834,
        1835,
        1837,
        1838,
        1840,
        1844,
        1845,
        1846,
        1847,
        1849,
        1850,
        1851,
        1854,
        1855,
        1856,
        1857,
        1859,
        1860,
        1861,
        1862,
        1863,
        1864,
        1865,
        1866,
        1869,
        1870,
        1872,
        1876,
        1877,
        1878,
        1879,
        1880,
        1881,
        1882,
        1883,
        1884,
        1886,
        1887,
        1888,
        1889,
        1893,
        1894,
        1895,
        1896,
        1897,
        1898,
        1899,
        1900,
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
