"""Check CN examples and independent oracles for 1701 to 1800."""

import sys, unittest, random, math, re, string
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product, chain
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch
from test_hot100 import ListNode, linked

BATCH = Batch("eighteenth", dict(ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from test_tenth import segments
from operator import xor
from functools import reduce


def neighbors(board, x, limit):
    i, j = x
    yield x
    for a, b in DIRS:
        for step in range(1, limit + 1):
            r, c = i + a * step, j + b * step
            if (r, c) not in board:
                break
            yield (r, c)


def mouse_oracle(grid, catJump, mouseJump):
    cells = {
        (i, j): x for i, row in enumerate(grid) for j, x in enumerate(row) if x != "#"
    }
    inv = {v: k for k, v in cells.items()}
    win = {
        (m, c, t)
        for m in cells
        if m == inv["F"]
        for c in cells
        if c != m
        for t in (0, 1)
    }
    moves = [
        {p: list(neighbors(cells, p, step)) for p in cells}
        for step in (mouseJump, catJump)
    ]
    pairs = [(m, c) for m in cells for c in cells if m != c and inv["F"] not in (m, c)]
    for _ in range(1000):
        nxt = win.copy()
        for m, c in pairs:
            if any((x, c, 1) in win for x in moves[0][m]):
                nxt.add((m, c, 0))
            if all((m, x, 0) in win for x in moves[1][c]):
                nxt.add((m, c, 1))
        if nxt == win:
            break
        win = nxt
    return (inv["M"], inv["C"], 0) in win


@lru_cache(None)
def rooted(n):
    counts = Counter()
    for root in range(n):
        others = set(range(n)) - {root}
        options = [[x for x in range(n) if x != i] for i in others]
        for seq in product(*options):
            parent = dict(zip(others, seq))
            pairs = set()
            valid = True
            for v in others:
                x = v
                visited = {x}
                while x != root:
                    x = parent[x]
                    if x in visited:
                        valid = False
                        break
                    visited.add(x)
                    pairs.add((min(v, x), max(v, x)))
                if not valid:
                    break
            if valid:
                counts[frozenset(pairs)] += 1
    return counts


def boxes(count):
    def shapes(left, width):
        if not left:
            yield ()
        for v in range(1, min(width, left) + 1):
            for rest in shapes(left - v, v):
                yield (v,) + rest

    def volume(shape):
        area = sum(shape)
        while shape:
            shape = tuple(min(w - 1, v) for w, v in zip(shape, shape[1:]) if w > 1)
            area += sum(shape)
        return area

    for i in range(1, count + 1):
        if any(volume(s) >= count for s in shapes(i, i)):
            return i


def sales(counts, qs):
    days = defaultdict(lambda: {0})
    sweets = [i for i, c in enumerate(counts) for _ in range(c)]
    possible = []
    for k, d, cap in qs:
        if d >= len(sweets):
            possible.append(False)
            continue
        for i in range(1, d + 1):
            if (cap, i) not in days:
                days[cap, i] = {
                    j + c
                    for j in days[cap, i - 1]
                    for c in range(1, min(cap, len(sweets) - j) + 1)
                }
        possible.append(any(k in sweets[j : j + cap] for j in days[cap, d]))
    return possible


def apples(a, b):
    slots = {}

    def augment(i, seen):
        for day in range(i, i + b[i]):
            if day in seen:
                continue
            seen.add(day)
            if day not in slots or augment(slots[day], seen):
                slots[day] = i
                return True
        return False

    for i, x in enumerate(a):
        for _ in range(x):
            augment(i, set())
    return len(slots)


def shelves(a, k):
    dp = [0] + [10**20] * ((1 << len(a)) - 1)
    weights = [
        sum(v for i, v in enumerate(a) if mask >> i & 1) for mask in range(len(dp))
    ]
    for _ in range(k):
        new = dp.copy()
        for mask in range(1, len(dp)):
            sub = mask
            while sub:
                new[mask] = min(new[mask], max(weights[sub], dp[sub ^ mask]))
                sub = (sub - 1) & mask
        dp = new
    return dp[-1]


def check(t, n, fn, args, expected, public):
    a, *more = args
    b = more[0] if more else None
    c = more[1] if len(more) > 1 else None
    if n == 1721:
        root, nodes = linked(a)
        got = fn(root, b)
        t.assertIs(got, root)
        for x in nodes:
            t.assertIs(got, x)
            got = got.next
        t.assertIsNone(got)
        got = [x.val for x in nodes]
    else:
        got = fn(*deepcopy(args))
    if n == 1743:
        t.assertEqual(set(got), set(chain.from_iterable(a)))
        t.assertEqual(len(got), len(a) + 1)
        t.assertCountEqual(
            [sorted(p) for p in a], [sorted(p) for p in zip(got, got[1:])]
        )
        if expected is not None:
            t.assertIn(got, [expected, expected[::-1]])
        return
    if n == 1776:
        want = [
            min((Fraction(y - x, v - w) for y, w in a[i + 1 :] if v > w), default=-1)
            for i, (x, v) in enumerate(a)
        ]
        for row in (want, expected):
            if row is not None:
                t.assertEqual(len(got), len(row))
                for x, y in zip(got, row):
                    t.assertAlmostEqual(x, float(y), delta=1e-5)
        return
    if public and expected is not None:
        if n in (1701, 1792):
            t.assertAlmostEqual(got, expected, delta=1e-5)
        else:
            t.assertEqual(got, expected)
        return
    if n == 1701:
        waits = []
        for i, (when, cost) in enumerate(a):
            waits.append(
                max(a[j][0] + sum(t[1] for t in a[j : i + 1]) for j in range(i + 1))
                - when
            )
        want = sum(waits) / len(a)
    elif n == 1702:
        seen = {a}
        q = [a]
        for s in q:
            for i in range(len(s) - 1):
                if s[i + 1] == "0":
                    u = s[:i] + ("10" if s[i] == "0" else "01") + s[i + 2 :]
                    if u not in seen:
                        seen.add(u)
                        q.append(u)
        want = max(seen)
    elif n == 1703:
        q = [(tuple(a), 0)]
        seen = {tuple(a)}
        for v, d in q:
            if any(all(v[i : i + b]) for i in range(len(v) - b + 1)):
                want = d
                break
            for i in range(len(v) - 1):
                p = v[:i] + (v[i + 1], v[i]) + v[i + 2 :]
                if p not in seen:
                    seen.add(p)
                    q.append((p, d + 1))
    elif n == 1704:

        def vowels(s):
            return len(re.findall("[aeiou]", s.lower()))

        want = vowels(a[: len(a) // 2]) == vowels(a[len(a) // 2 :])
    elif n == 1705:
        want = apples(a, b)
    elif n == 1706:
        want = []
        for j in range(len(a[0])):
            for row in a:
                nxt = j + row[j]
                if not 0 <= nxt < len(row) or row[nxt] != row[j]:
                    j = -1
                    break
                j = nxt
            want.append(j)
    elif n == 1707:
        want = [max((x ^ v for v in a if v <= m), default=-1) for x, m in b]
    elif n == 1710:
        want = sum(sorted([v for q, v in a for _ in range(q)], reverse=True)[:b])
    elif n == 1711:
        want = sum((x + y) in {2**i for i in range(22)} for x, y in combinations(a, 2))
    elif n == 1712:
        want = sum(
            sum(a[:i]) <= sum(a[i:j]) <= sum(a[j:])
            for i, j in combinations(range(1, len(a)), 2)
        )
    elif n == 1713:

        def ok(sub):
            it = iter(b)
            return all(x in it for x in sub)

        want = len(a) - max(len(v) for v in subsets(a) if ok(v))
    elif n == 1716:
        want = sum(1 + i // 7 + i % 7 for i in range(a))
    elif n == 1717:

        @lru_cache(None)
        def gain(s):
            return max(
                [0]
                + [
                    (b if s[i] == "a" else c) + gain(s[:i] + s[i + 2 :])
                    for i in range(len(s) - 1)
                    if s[i : i + 2] in ("ab", "ba")
                ]
            )

        want = gain(a)
    elif n == 1718:

        def fill(s, k):
            if k == 1:
                yield tuple(x or 1 for x in s)
                return
            for i in range(len(s) - k):
                if s[i] == s[i + k] == 0:
                    s[i] = s[i + k] = k
                    yield from fill(s, k - 1)
                    s[i] = s[i + k] = 0

        want = list(max(fill([0] * (2 * a - 1), a)))
    elif n == 1719:
        v = sorted(set(chain.from_iterable(a)))
        key = frozenset((v.index(x), v.index(y)) for x, y in a)
        want = min(2, rooted(len(v))[key])
    elif n == 1720:
        t.assertEqual(got[0], b)
        t.assertEqual([x ^ y for x, y in zip(got, got[1:])], a)
        return
    elif n == 1721:
        want = a.copy()
        want[b - 1], want[-b] = a[-b], a[b - 1]
    elif n == 1722:
        q = [tuple(a)]
        seen = set(q)
        for v in q:
            for i, j in c:
                p = list(v)
                p[i], p[j] = p[j], p[i]
                if tuple(p) not in seen:
                    q.append(tuple(p))
                    seen.add(tuple(p))
        want = min(sum(x != y for x, y in zip(v, b)) for v in q)
    elif n == 1723:
        want = shelves(a, b)
    elif n == 1725:
        want = max(
            sum(l >= x and w >= x for l, w in a) for x in [max(min(row) for row in a)]
        )
    elif n == 1726:
        want = sum(x * y == v * w for x, y, v, w in permutations(a, 4))
    elif n == 1727:
        want = max(
            (j - i) * sum(all(col) for col in zip(*a[i:j]))
            for i, j in combinations(range(len(a) + 1), 2)
        )
    elif n == 1728:
        want = mouse_oracle(a, b, c)
    elif n == 1732:
        want = max(sum(a[:i]) for i in range(len(a) + 1))
    elif n == 1733:

        def legal(mask, x):
            known = [
                set(y) | ({x} if mask >> i & 1 else set()) for i, y in enumerate(b)
            ]
            return all(known[u - 1] & known[v - 1] for u, v in c)

        want = min(
            mask.bit_count()
            for mask in range(1 << len(b))
            if any(legal(mask, x) for x in range(1, a + 1))
        )
    elif n == 1734:
        t.assertEqual(sorted(got), list(range(1, len(a) + 2)))
        t.assertEqual([x ^ y for x, y in zip(got, got[1:])], a)
        return
    elif n == 1735:

        @lru_cache(None)
        def ways(n, x):
            if n == 1:
                return 1
            return sum(ways(n - 1, x // v) for v in range(1, x + 1) if x % v == 0)

        want = [ways(*q) for q in a]
    elif n == 1736:
        times = (f"{i // 60:02d}:{i % 60:02d}" for i in reversed(range(1440)))
        want = next(x for x in times if all(c == "?" or c == d for c, d in zip(a, x)))
    elif n == 1737:
        choices = [sum(x != z for x in a + b) for z in string.ascii_lowercase]
        for z in string.ascii_lowercase[1:]:
            for s, u in ((a, b), (b, a)):
                choices.append(sum(x >= z for x in s) + sum(x < z for x in u))
        want = min(choices)
    elif n == 1738:
        vals = [
            reduce(xor, (v for row in a[:i] for v in row[:j]))
            for i in range(1, len(a) + 1)
            for j in range(1, len(a[0]) + 1)
        ]
        want = sorted(vals)[-b]
    elif n == 1739:
        want = boxes(a)
    elif n == 1742:
        want = max(Counter(sum(map(int, str(i))) for i in range(a, b + 1)).values())
    elif n == 1744:
        want = sales(a, b)
    elif n == 1745:
        want = any(
            all(x == x[::-1] for x in (a[:i], a[i:j], a[j:]))
            for i, j in combinations(range(1, len(a)), 2)
        )
    elif n == 1748:
        want = sum(x for x in a if a.count(x) == 1)
    elif n == 1749:
        want = max(abs(sum(x)) for x in segments(a))
    elif n == 1750:

        @lru_cache(None)
        def short(s):
            return min(
                [len(s)]
                + [
                    short(s[i:j])
                    for i in range(1, len(s))
                    for j in range(i, len(s))
                    if len(set(s[:i] + s[j:])) == 1
                ]
            )

        want = short(a)
    elif n == 1751:
        want = max(
            sum(x[2] for x in sub)
            for sub in subsets(a)
            if len(sub) <= b
            and all(x[1] < y[0] or y[1] < x[0] for x, y in combinations(sub, 2))
        )
    elif n == 1752:
        want = any(a[i:] + a[:i] == sorted(a) for i in range(len(a)))
    elif n == 1753:

        @lru_cache(None)
        def play(state):
            return max(
                [0]
                + [
                    1 + play(tuple(x - (k in (i, j)) for k, x in enumerate(state)))
                    for i, j in combinations(range(3), 2)
                    if state[i] and state[j]
                ]
            )

        want = play(tuple(args))
    elif n == 1754:

        @lru_cache(None)
        def merge(x, y):
            if not x or not y:
                return x + y
            return max(x[0] + merge(x[1:], y), y[0] + merge(x, y[1:]))

        want = merge(a, b)
    elif n == 1755:
        want = min(abs(sum(x) - b) for x in subsets(a))
    elif n == 1758:
        want = min(sum(x != y for x, y in zip(a, p * len(a))) for p in ("10", "01"))
    elif n == 1759:
        want = sum(len(set(s)) == 1 for s in segments(a))
    elif n == 1760:

        @lru_cache(None)
        def cost(k, j):
            if j == len(a):
                return 0
            return min(
                max((a[j] + v) // (v + 1), cost(k - v, j + 1))
                for v in range(min(a[j], k + 1))
            )

        want = cost(b, 0)
    elif n == 1761:
        edges = {tuple(sorted(row)) for row in b}
        want = min(
            (
                sum((x in sub) != (y in sub) for x, y in b)
                for sub in combinations(range(1, a + 1), 3)
                if all(e in edges for e in combinations(sub, 2))
            ),
            default=-1,
        )
    elif n == 1763:
        want = max(
            (s for s in segments(a) if all(x.swapcase() in s for x in s)),
            key=len,
            default="",
        )
    elif n == 1764:

        def choose(i, j):
            return i == len(a) or any(
                a[i] == b[x : x + len(a[i])] and choose(i + 1, x + len(a[i]))
                for x in range(j, len(b))
            )

        want = choose(0, 0)
    elif n == 1765:
        water = [(i, j) for i, row in enumerate(a) for j, x in enumerate(row) if x]
        want = [
            [min(abs(i - u) + abs(j - v) for u, v in water) for j in range(len(row))]
            for i, row in enumerate(a)
        ]
    elif n == 1766:
        parents = {0: -1}
        q = [0]
        for i in q:
            for x, y in b:
                if i in (x, y):
                    j = x + y - i
                    if j not in parents:
                        q.append(j)
                        parents[j] = i
        want = []
        for i, val in enumerate(a):
            p = parents[i]
            while p != -1 and math.gcd(val, a[p]) != 1:
                p = parents[p]
            want.append(p)
    elif n == 1768:
        h = min(len(a), len(b))
        want = "".join(chain.from_iterable(zip(a, b))) + a[h:] + b[h:]
    elif n == 1769:
        want = [
            sum(abs(i - j) for j, c in enumerate(a) if c == "1") for i in range(len(a))
        ]
    elif n == 1770:

        def scores(x, y):
            if not y:
                return 0
            return max(
                x[0] * y[0] + scores(x[1:], y[1:]), x[-1] * y[0] + scores(x[:-1], y[1:])
            )

        want = scores(a, b)
    elif n == 1771:
        want = max(
            (
                len(x + y)
                for x in subsets(a)
                if x
                for y in subsets(b)
                if y and x + y == (x + y)[::-1]
            ),
            default=0,
        )
    elif n == 1773:
        want = sum(dict(zip(("type", "color", "name"), row))[b] == c for row in a)
    elif n == 1774:
        want = min(
            (
                x + sum(u * v for u, v in zip(b, rep))
                for x in a
                for rep in product(range(3), repeat=len(b))
            ),
            key=lambda x: (abs(c - x), x),
        )
    elif n == 1775:

        def convert(row):
            d = {0: 0}
            for x in row:
                nxt = defaultdict(lambda: 999)
                for cost, v in d.items():
                    for k in range(1, 7):
                        nxt[cost + k] = min(nxt[cost + k], v + (k != x))
                d = nxt
            return d

        x, y = convert(a), convert(b)
        want = min((x[k] + y[k] for k in x.keys() & y.keys()), default=-1)
    elif n == 1779:
        want = min(
            (
                (abs(a - x) + abs(b - y), i)
                for i, (x, y) in enumerate(c)
                if a == x or b == y
            ),
            default=(0, -1),
        )[1]
    elif n == 1780:
        want = any(sum(s) == a for s in subsets([3**i for i in range(9)]))
    elif n == 1781:

        def beauty(s):
            freq = Counter(s).values()
            return max(freq) - min(freq)

        want = sum(beauty(s) for s in segments(a))
    elif n == 1782:
        size = [
            sum(i in row or j in row for row in b)
            for i, j in combinations(range(1, a + 1), 2)
        ]
        want = [sum(x > q for x in size) for q in c]
    elif n == 1784:
        want = len(re.findall("1+", a)) == 1
    elif n == 1785:
        want = 0
        remaining = {sum(a)}
        while c not in remaining:
            remaining = {v + x for v in remaining for x in range(-b, b + 1)}
            want += 1
    elif n == 1786:
        d = [math.inf] * (a + 1)
        d[a] = 0
        adj = [set() for _ in d]
        for x, y, w in b:
            adj[x].add(y)
            adj[y].add(x)
        for _ in range(a):
            for x, y, w in b:
                d[x] = min(d[x], d[y] + w)
                d[y] = min(d[y], d[x] + w)

        def paths(i):
            if i == a:
                return 1
            return sum(paths(j) for j in adj[i] if d[i] > d[j])

        want = paths(1)
    elif n == 1787:
        want = min(
            sum(x != p[i % b] for i, x in enumerate(a))
            for p in product(range(4), repeat=b)
            if reduce(xor, p) == 0
        )
    elif n == 1790:

        def swap(i, j):
            s = list(a)
            s[i], s[j] = s[j], s[i]
            return "".join(s)

        want = a == b or any(swap(i, j) == b for i, j in combinations(range(len(a)), 2))
    elif n == 1791:
        want = Counter(chain.from_iterable(a)).most_common(1)[0][0]
    elif n == 1792:

        def scores(i, k):
            if i == len(a) - 1:
                return Fraction(a[i][0] + k, a[i][1] + k)
            return max(
                Fraction(a[i][0] + v, a[i][1] + v) + scores(i + 1, k - v)
                for v in range(k + 1)
            )

        want = float(scores(0, b) / len(a))
    elif n == 1793:
        want = max(
            min(a[i:j]) * (j - i)
            for i in range(b + 1)
            for j in range(b + 1, len(a) + 1)
        )
    elif n == 1796:
        digits = sorted(set(map(int, re.findall("[0-9]", a))))
        want = digits[-2] if len(digits) >= 2 else -1
    elif n == 1798:
        reach = set(map(sum, subsets(a)))
        want = next(i for i in range(sum(a) + 2) if i not in reach)
    elif n == 1799:

        def matching(row, gs):
            if not row:
                return sum(i * v for i, v in enumerate(sorted(gs), 1))
            return max(
                matching(row[1:i] + row[i + 1 :], gs + [math.gcd(row[0], row[i])])
                for i in range(1, len(row))
            )

        want = matching(a, [])
    elif n == 1800:
        want = max(sum(v) for v in segments(a) if all(x < y for x, y in zip(v, v[1:])))
    else:
        raise AssertionError(n)
    if n in (1701, 1792):
        t.assertAlmostEqual(got, want, delta=1e-9)
    else:
        t.assertEqual(got, want, args)


def generate(n):
    r = random.Random(60000 + n)
    ri = r.randint

    def nums(k, lo=1, hi=12):
        return [ri(lo, hi) for _ in range(k)]

    def word(k, abc="abc"):
        return "".join(r.choices(abc, k=k))

    for _ in range(80):
        size = ri(3, 9)
        m, h = ri(1, 5), ri(1, 5)
        a = nums(size)
        if n == 1701:
            yield [sorted([[v, w] for v, w in zip(a, nums(size))], key=lambda p: p[0])]
        elif n == 1702:
            yield [word(size, "01")]
        elif n == 1703:
            v = nums(size, 0, 1)
            v[ri(0, size - 1)] = 1
            yield [v, ri(1, sum(v))]
        elif n == 1704:
            yield [word(size * 2, "aeIOUxyBZ")]
        elif n == 1705:
            v = nums(size, 0, 3)
            yield [v, [ri(1, 7) if x else 0 for x in v]]
        elif n == 1706:
            yield [[r.choices([-1, 1], k=h) for i in range(m)]]
        elif n == 1707:
            yield [nums(size, 0, 10**9), [nums(2, 0, 10**9) for i in a]]
        elif n == 1710:
            yield [[[v, ri(1, 10)] for v in a], ri(1, 60)]
        elif n == 1711:
            yield [nums(size, 0, 16)]
        elif n == 1712:
            yield [nums(size, 0, 6)]
        elif n == 1713:
            yield [r.sample(range(1, 15), size), a]
        elif n == 1716:
            yield [ri(1, 1000)]
        elif n == 1717:
            yield [word(size + 4, "aabbc"), m, h]
        elif n == 1718:
            yield [ri(1, 7)]
        elif n == 1719:
            labels = sorted(r.sample(range(1, 501), ri(2, 5)))
            pairs = [list(p) for p in combinations(labels, 2)]
            yield [r.sample(pairs, ri(1, len(pairs)))]
        elif n == 1720:
            yield [a, ri(0, 30)]
        elif n == 1721:
            yield [a, ri(1, size)]
        elif n == 1722:
            yield [
                nums(m + 1, 1, 4),
                nums(m + 1, 1, 4),
                [r.sample(range(m + 1), 2) for _ in range(ri(0, 7))],
            ]
        elif n == 1723:
            yield [a[:7], ri(1, min(size, 7))]
        elif n == 1725:
            yield [[r.sample(range(1, 20), 2) for _ in a]]
        elif n == 1726:
            yield [r.sample(range(1, 18), size)]
        elif n == 1727:
            yield [[nums(h, 0, 1) for i in range(m)]]
        elif n == 1728:
            grid = list("MCF" + word(ri(1, 3) * 3, "...#"))
            r.shuffle(grid)
            yield [["".join(grid[i : i + 3]) for i in range(0, len(grid), 3)], m, h]
        elif n == 1732:
            yield [nums(size, -9, 9)]
        elif n == 1733:
            groups = [r.sample(range(1, m + 1), ri(1, m)) for _ in range(h + 1)]
            pairs = list(combinations(range(1, h + 2), 2))
            yield [m, groups, r.sample(pairs, ri(1, len(pairs)))]
        elif n == 1734:
            p = r.sample(range(1, 2 * size + 2), 2 * size + 1)
            yield [[x ^ y for x, y in zip(p, p[1:])]]
        elif n == 1735:
            yield [[[ri(1, 7), ri(1, 80)] for i in a]]
        elif n == 1736:
            s = f"{ri(0, 23):02d}:{ri(0, 59):02d}"
            yield ["".join(x if x == ":" or ri(0, 1) else "?" for x in s)]
        elif n == 1737:
            yield [word(size, "abcxyz"), word(m, "abcxyz")]
        elif n == 1738:
            yield [[nums(h, 0, 10**6) for _ in range(m)], ri(1, m * h)]
        elif n == 1739:
            yield [ri(1, 35)]
        elif n == 1742:
            x = ri(1, 99600)
            yield [x, ri(x, x + 400)]
        elif n == 1743:
            row = r.sample(range(-50, 51), size)
            p = [r.sample([x, y], 2) for x, y in zip(row, row[1:])]
            r.shuffle(p)
            yield [p]
        elif n == 1744:
            yield [a, [[ri(0, size - 1), ri(0, sum(a)), ri(1, 9)] for i in range(m)]]
        elif n == 1745:
            yield [word(size + 1)]
        elif n == 1748:
            yield [a]
        elif n == 1749:
            yield [nums(size, -10, 10)]
        elif n == 1750:
            yield [word(size)]
        elif n == 1751:
            yield [[[x, x + ri(0, 3), v] for x, v in zip(a, nums(size))], ri(1, size)]
        elif n == 1752:
            yield [sorted(a)[m:] + sorted(a)[:m] if ri(0, 1) else a]
        elif n == 1753:
            yield [m, h, size]
        elif n == 1754:
            yield [word(size), word(m)]
        elif n == 1755:
            yield [nums(size, -15, 15), ri(-25, 25)]
        elif n == 1758:
            yield [word(size, "01")]
        elif n == 1759:
            yield [word(size)]
        elif n == 1760:
            yield [a, ri(1, 14)]
        elif n == 1761:
            edges = list(combinations(range(1, size + 1), 2))
            yield [size, r.sample(edges, ri(1, len(edges)))]
        elif n == 1763:
            yield [word(size + 4, "aAbBcC")]
        elif n == 1764:
            yield [[nums(ri(1, 3), 0, 1) for _ in range(m)], nums(size * 2, 0, 1)]
        elif n == 1765:
            water = [nums(h, 0, 1) for _ in range(m)]
            water[ri(0, m - 1)][ri(0, h - 1)] = 1
            yield [water]
        elif n == 1766:
            yield [nums(size, 1, 50), [[i, ri(0, i - 1)] for i in range(1, size)]]
        elif n == 1768:
            yield [word(m), word(size)]
        elif n == 1769:
            yield [word(size, "01")]
        elif n == 1770:
            yield [nums(size, -10, 10), nums(ri(1, size), -10, 10)]
        elif n == 1771:
            yield [word(m), word(h)]
        elif n == 1773:
            yield [
                [[word(1) for _ in range(3)] for i in a],
                r.choice(["color", "type", "name"]),
                word(1),
            ]
        elif n == 1774:
            yield [a, nums(m), ri(1, 40)]
        elif n == 1775:
            yield [nums(size, 1, 6), nums(m, 1, 6)]
        elif n == 1776:
            yield [
                [list(p) for p in zip(sorted(r.sample(range(1, 50), size)), nums(size))]
            ]
        elif n == 1779:
            yield [m, h, [nums(2) for _ in a]]
        elif n == 1780:
            yield [ri(1, 10000)]
        elif n == 1781:
            yield [word(size + 6)]
        elif n == 1782:
            yield [
                size,
                [r.sample(range(1, size + 1), 2) for _ in range(m * 3)],
                nums(h, 0, m * 3 - 1),
            ]
        elif n == 1784:
            yield ["1" + word(size, "01")]
        elif n == 1785:
            yield [nums(size, -m, m), m, ri(-30, 30)]
        elif n == 1786:
            p = {(i, i + 1) for i in range(1, size)}
            p.update(tuple(sorted(r.sample(range(1, size + 1), 2))) for v in a)
            yield [size, [[i, j, ri(1, 10)] for i, j in sorted(p)]]
        elif n == 1787:
            yield [nums(size, 0, 3), ri(1, min(size, 5))]
        elif n == 1790:
            yield [word(m), word(m)]
        elif n == 1791:
            center = ri(1, size)
            yield [
                [r.sample([i, center], 2) for i in range(1, size + 1) if i != center]
            ]
        elif n == 1792:
            yield [[[ri(1, x), x] for x in a[:m]], h]
        elif n == 1793:
            yield [a, ri(0, size - 1)]
        elif n == 1796:
            yield [word(size, "abc0123456789")]
        elif n == 1798:
            yield [a]
        elif n == 1799:
            yield [nums(2 * ri(1, 4))]
        elif n == 1800:
            yield [a]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1701,
        1702,
        1703,
        1704,
        1705,
        1706,
        1707,
        1710,
        1711,
        1712,
        1713,
        1716,
        1717,
        1718,
        1719,
        1720,
        1721,
        1722,
        1723,
        1725,
        1726,
        1727,
        1728,
        1732,
        1733,
        1734,
        1735,
        1736,
        1737,
        1738,
        1739,
        1742,
        1743,
        1744,
        1745,
        1748,
        1749,
        1750,
        1751,
        1752,
        1753,
        1754,
        1755,
        1758,
        1759,
        1760,
        1761,
        1763,
        1764,
        1765,
        1766,
        1768,
        1769,
        1770,
        1771,
        1773,
        1774,
        1775,
        1776,
        1779,
        1780,
        1781,
        1782,
        1784,
        1785,
        1786,
        1787,
        1790,
        1791,
        1792,
        1793,
        1796,
        1798,
        1799,
        1800,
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
