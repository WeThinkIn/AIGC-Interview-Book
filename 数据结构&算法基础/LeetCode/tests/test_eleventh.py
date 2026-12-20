"""Check CN examples and independent oracles for 1001 to 1100."""

import sys, unittest, random, math, re, bisect
from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations, product
from pathlib import Path
from functools import lru_cache

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode, ListNode, linked, collect
from test_lcr_a import random_bst
from test_core import serialize

BATCH = Batch("eleventh", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from statistics import median
from test_tenth import blocks, segments


def printdepth(p, d=0):
    if not p:
        return ""
    if p.right and not p.left:
        raise AssertionError("single child must be on the left")
    return "-" * d + str(p.val) + printdepth(p.left, d + 1) + printdepth(p.right, d + 1)


def root_paths(p, prev=()):
    if p:
        here = prev + (p,)
        if not p.left and not p.right:
            yield here
        yield from root_paths(p.left, here)
        yield from root_paths(p.right, here)


def check_trees(t, n, fn, args, expected):
    a = args[0]
    if n == 1008:
        p = fn(a[:])
        t.assertEqual([q.val for q in nodes(p)], a)
        t.assertEqual([q.val for q in nodes(p, "in")], sorted(a))
        got = serialize(p)
    elif n == 1028:
        p = fn(a)
        t.assertEqual(printdepth(p), a)
        got = serialize(p)
    elif n == 1019:
        p, refs = linked(a)
        got = fn(p)
        t.assertEqual(collect(p), refs)
        t.assertEqual(
            got, [next((v for v in a[i + 1 :] if v > x), 0) for i, x in enumerate(a)]
        )
    else:
        p = tree(a)
        ways = list(root_paths(p))
        if n == 1022:
            want = sum(int("".join(str(v.val) for v in row), 2) for row in ways)
            got = fn(p)
        elif n == 1026:
            want = max(
                abs(i.val - j.val) for row in ways for i, j in combinations(row, 2)
            )
            got = fn(p)
        elif n == 1080:
            keep = set(
                v for row in ways if sum(x.val for x in row) >= args[1] for v in row
            )
            for v in list(keep):
                if v.left not in keep:
                    v.left = None
                if v.right not in keep:
                    v.right = None
            want = serialize(p) if keep else []
            v = fn(tree(a), args[1])
            got = serialize(v) if v else []
        else:
            raise AssertionError(n)
        t.assertEqual(got, want)
    if expected is not None:
        t.assertEqual(got, expected)


@lru_cache(None)
def moves(state, inner):
    if state[-1] - state[0] + 1 == len(state):
        return (0, 0)
    options = []
    for a in [state[1:], state[:-1]]:
        for pos in range(state[0] + 1, state[-1]):
            if pos in a or inner and not a[0] < pos < a[-1]:
                continue
            options.append(moves(tuple(sorted(a + (pos,))), inner))
    return 1 + min(x for x, y in options), 1 + max(y for x, y in options)


def gridroute(blocked, start, end):
    vertices = blocked + [start, end]

    def line(values):
        return sorted({v + d for v in values for d in [-1, 0, 1] if 0 <= v + d < 10**6})

    xs, ys = map(line, zip(*vertices))
    point = lambda p: (xs.index(p[0]), ys.index(p[1]))
    walls = set(map(point, blocked))
    q = [point(start)]
    seen = set(q)
    for i, j in q:
        if (i, j) == point(end):
            return True
        for u, v in DIRS:
            x = i + u
            y = j + v
            if 0 <= x < len(xs) and 0 <= y < len(ys) and (x, y) not in seen | walls:
                seen.add((x, y))
                q.append((x, y))
    return False


def trig(a):
    @lru_cache(None)
    def solve(xs):
        if len(xs) == 3:
            return math.prod(xs)
        return min(
            xs[i - 1] * u * xs[(i + 1) % len(xs)] + solve(xs[:i] + xs[i + 1 :])
            for i, u in enumerate(xs)
        )

    return solve(tuple(a))


def superseq(x, y):
    it = iter(y)
    return all(c in it for c in x)


def expand(text):
    if "{" not in text:
        return {text}
    i = text.index("{")
    j = i + 1
    depth = 1
    start = j
    pieces = []
    while depth:
        c = text[j]
        if c == "{":
            depth += 1
        if depth == 1 and c in ",}":
            pieces.append(text[start:j])
            start = j + 1
        if c == "}":
            depth -= 1
        j += 1
    return set().union(*(expand(text[:i] + x + text[j:]) for x in pieces))


def clumsy(n):
    terms = [n]
    for i, k in enumerate(range(n - 1, 0, -1)):
        if i % 4 == 0:
            terms[-1] *= k
        elif i % 4 == 1:
            terms[-1] = (1 if terms[-1] > 0 else -1) * (abs(terms[-1]) // k)
        else:
            terms.append(k if i % 4 == 2 else -k)
    return sum(terms)


@lru_cache(None)
def wins(x):
    return any(not wins(x - i) for i in range(1, x) if x % i == 0)


def val(a):
    return sum(x * (-2) ** i for i, x in enumerate(reversed(a)))


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (1008, 1019, 1022, 1026, 1028, 1080):
        return check_trees(t, n, fn, args, expected)
    if n == 1032:
        vals = args[1]
        obj = fn(*deepcopy(vals[0]))
        s = ""
        got = [None]
        for method, row in zip(a[1:], vals[1:]):
            s += row[0]
            got.append(getattr(obj, method)(*row))
            t.assertEqual(got[-1], s.endswith(tuple(vals[0][0])))
        want = got
    elif n == 1089:
        got = a[:]
        t.assertIsNone(fn(got))
        want = [x for x in a for _ in range(2 if x == 0 else 1)][: len(a)]
    else:
        got = fn(*deepcopy(args))
        if n == 1001:
            live = set(map(tuple, args[1]))
            want = []
            for x, y in args[2]:
                want.append(
                    int(
                        any(
                            x == u or y == v or abs(x - u) == abs(y - v)
                            for u, v in live
                        )
                    )
                )
                live = {(u, v) for u, v in live if max(abs(x - u), abs(y - v)) > 1}
        elif n == 1002:
            want = sorted(
                c for c in set(a[0]) for _ in range(min(w.count(c) for w in a))
            )
        elif n == 1003:
            want = a
            while "abc" in want:
                want = want.replace("abc", "")
            want = not want
        elif n == 1004:
            want = max(
                (len(b) for b in segments(a) if b.count(0) <= args[1]), default=0
            )
        elif n == 1005:
            want = max(
                sum(-x if i in sub else x for i, x in enumerate(a))
                for sub in subsets(range(len(a)))
                if len(sub) <= args[1] and (args[1] - len(sub)) % 2 == 0
            )
        elif n == 1006:
            want = clumsy(a)
        elif n == 1007:

            def valid(s):
                return any(
                    len({args[b ^ (i in s)][i] for i in range(len(a))}) == 1
                    for b in [0, 1]
                )

            want = next((len(s) for s in subsets(range(len(a))) if valid(s)), -1)
        elif n == 1009:
            want = int(format(a, "b").translate(str.maketrans("01", "10")), 2)
        elif n == 1010:
            want = sum((x + y) % 60 == 0 for x, y in combinations(a, 2))
        elif n == 1011:

            def capacity(s):
                cuts = (0,) + s + (len(a),)
                return max(sum(a[i:j]) for i, j in zip(cuts, cuts[1:]))

            want = min(map(capacity, combinations(range(1, len(a)), args[1] - 1)))
        elif n == 1012:
            want = sum(len(set(str(x))) != len(str(x)) for x in range(1, a + 1))
        elif n == 1013:
            want = any(
                sum(a[:i]) == sum(a[i:j]) == sum(a[j:])
                for i, j in combinations(range(1, len(a)), 2)
            )
        elif n == 1014:
            want = max(a[i] + a[j] + i - j for i, j in combinations(range(len(a)), 2))
        elif n == 1015:
            want = next((i for i in range(1, a + 1) if int("1" * i) % a == 0), -1)
        elif n == 1016:
            want = all(format(i, "b") in a for i in range(1, args[1] + 1))
        elif n in (1017, 1073):
            digits = list(map(int, got))
            t.assertTrue(digits and set(digits) <= {0, 1})
            t.assertTrue(len(digits) == 1 or digits[0])
            t.assertEqual(val(digits), a if n == 1017 else sum(map(val, args)))
            want = got
        elif n == 1018:
            s = "".join(map(str, a))
            want = [int(s[: i + 1], 2) % 5 == 0 for i in range(len(s))]
        elif n == 1020:
            m, h = len(a), len(a[0])
            islands = blocks(
                (i, j) for i, row in enumerate(a) for j, c in enumerate(row) if c
            )
            want = sum(
                len(xs)
                for xs in islands
                if all(0 < i < m - 1 and 0 < j < h - 1 for i, j in xs)
            )
        elif n == 1021:
            i = 0
            want = ""
            for j in range(len(a)):
                if a[i : j + 1].count("(") == a[i : j + 1].count(")"):
                    want += a[i + 1 : j]
                    i = j + 1
        elif n == 1023:
            pattern = args[1]
            exp = "[a-z]*" + "[a-z]*".join(pattern) + "[a-z]*"
            want = [bool(re.fullmatch(exp, s)) for s in a]
        elif n == 1024:
            best = [0] + [math.inf] * args[1]
            for t0 in range(1, args[1] + 1):
                best[t0] = min(
                    (best[x] + 1 for x, y in a if x < t0 <= y), default=math.inf
                )
            want = -1 if best[-1] == math.inf else best[-1]
        elif n == 1025:
            want = wins(a)
        elif n == 1027:
            want = max(
                len(b)
                for b in subsets(a)
                if len({x - y for x, y in zip(b, b[1:])}) <= 1
            )
        elif n == 1029:
            want = min(
                sum(v[int(i in s)] for i, v in enumerate(a))
                for s in combinations(range(len(a)), len(a) // 2)
            )
        elif n == 1030:
            _, m, x, y = args
            distances = [abs(i - x) + abs(j - y) for i, j in got]
            t.assertEqual(distances, sorted(distances))
            t.assertCountEqual(map(tuple, got), product(range(a), range(m)))
            return
        elif n == 1031:
            _, p, q = args
            want = max(
                sum(a[i : i + p]) + sum(a[j : j + q])
                for i in range(len(a) - p + 1)
                for j in range(len(a) - q + 1)
                if i + p <= j or j + q <= i
            )
        elif n in (1033, 1040):
            want = list(moves(tuple(sorted(args if n == 1033 else a)), n == 1040))
        elif n == 1034:
            _, x, y, c = args
            group = next(
                s
                for s in blocks(
                    (i, j)
                    for i, row in enumerate(a)
                    for j, v in enumerate(row)
                    if v == a[x][y]
                )
                if (x, y) in s
            )
            want = deepcopy(a)
            for i, j in group:
                if any((i + u, j + v) not in group for u, v in DIRS):
                    want[i][j] = c
        elif n == 1035:
            want = max(len(s) for s in subsets(a) if superseq(s, args[1]))
        elif n == 1036:
            want = gridroute(*args)
        elif n == 1037:
            x, y, z = sorted(math.dist(p, q) for p, q in combinations(a, 2))
            want = abs(x + y - z) > 1e-9
        elif n == 1039:
            want = trig(a)
        elif n == 1041:
            cur = 0 + 0j
            direction = 1j
            for c in a * 4:
                if c == "G":
                    cur += direction
                else:
                    direction *= 1j if c == "L" else -1j
            want = cur == 0
        elif n == 1042:
            t.assertEqual(len(got), a)
            t.assertTrue(all(x in [1, 2, 3, 4] for x in got))
            t.assertTrue(all(got[x - 1] != got[y - 1] for x, y in args[1]))
            return
        elif n == 1043:

            def score(s):
                cuts = (0,) + s + (len(a),)
                if any(j - i > args[1] for i, j in zip(cuts, cuts[1:])):
                    return -1
                return sum(max(a[i:j]) * (j - i) for i, j in zip(cuts, cuts[1:]))

            want = max(map(score, subsets(range(1, len(a)))))
        elif n == 1044:
            table = Counter(segments(a))
            t.assertTrue(not got or table[got] >= 2)
            t.assertEqual(
                len(got), max((len(k) for k, v in table.items() if v >= 2), default=0)
            )
            if expected is not None:
                t.assertEqual(len(got), len(expected))
            return
        elif n == 1046:
            left = sorted(a)
            while len(left) > 1:
                diff = left.pop() - left.pop()
                if diff:
                    bisect.insort(left, diff)
            want = left[0] if left else 0
        elif n == 1047:
            want = a
            while re.search(r"(.)\1", want):
                want = re.sub(r"(.)\1", "", want)
        elif n == 1048:

            @lru_cache(None)
            def chain_size(w):
                return 1 + max(
                    (
                        chain_size(v)
                        for v in a
                        if len(v) == len(w) + 1 and superseq(w, v)
                    ),
                    default=0,
                )

            want = max(map(chain_size, a))
        elif n == 1049:

            @lru_cache(None)
            def strike(row):
                if not row:
                    return 0
                if len(row) == 1:
                    return row[0]
                out = []
                for i, j in combinations(range(len(row)), 2):
                    rem = [x for k, x in enumerate(row) if k not in (i, j)]
                    if row[i] != row[j]:
                        rem.append(abs(row[i] - row[j]))
                    out.append(strike(tuple(sorted(rem))))
                return min(out)

            want = strike(tuple(sorted(a)))

        elif n == 1051:
            want = sum(i != j for i, j in zip(a, sorted(a)))
        elif n == 1052:
            _, angry, k = args
            want = max(
                sum(x for j, x in enumerate(a) if not angry[j] or i <= j < i + k)
                for i in range(len(a) - k + 1)
            )
        elif n == 1053:
            possible = []
            for i, j in combinations(range(len(a)), 2):
                b = a[:]
                b[i], b[j] = b[j], b[i]
                if b < a:
                    possible.append(b)
            want = max(possible, default=a)
        elif n == 1061:

            def rep(c):
                possible = {c}
                for _ in range(26):
                    for x, y in zip(a, args[1]):
                        if x in possible or y in possible:
                            possible.update((x, y))
                return min(possible)

            want = "".join(map(rep, args[2]))
        elif n == 1071:
            want = next(
                (
                    a[:k]
                    for k in range(len(a), 0, -1)
                    if all(a[:k] * (len(s) // k) == s for s in args)
                ),
                "",
            )
        elif n == 1072:
            want = max(
                sum(len({x ^ b for x, b in zip(row, mask)}) == 1 for row in a)
                for mask in product((0, 1), repeat=len(a[0]))
            )
        elif n == 1074:
            want = sum(
                sum(sum(row[j:v]) for row in a[i:u]) == args[1]
                for i, u in combinations(range(len(a) + 1), 2)
                for j, v in combinations(range(len(a[0]) + 1), 2)
            )
        elif n == 1078:
            w = a.split()
            want = [z for x, y, z in zip(w, w[1:], w[2:]) if [x, y] == args[1:]]
        elif n == 1079:
            want = sum(len(set(permutations(a, i))) for i in range(1, len(a) + 1))
        elif n == 1081:
            want = min(
                "".join(s)
                for s in combinations(a, len(set(a)))
                if len(s) == len(set(s))
            )
        elif n == 1090:
            _, labels, k, cap = args
            want = max(
                sum(a[i] for i in row)
                for row in subsets(range(len(a)))
                if len(row) <= k
                and max(Counter(labels[i] for i in row).values(), default=0) <= cap
            )
        elif n == 1091:
            size = len(a)
            cells = {
                (i, j) for i, row in enumerate(a) for j, v in enumerate(row) if v == 0
            }
            d = {(0, 0): 1} if (0, 0) in cells else {}
            for _ in cells:
                prev = d.copy()
                for i, j in cells:
                    for x, y in prev:
                        if max(abs(i - x), abs(j - y)) == 1:
                            d[i, j] = min(d.get((i, j), 10**6), prev[x, y] + 1)
                if prev == d:
                    break
            want = d.get((size - 1, size - 1), -1)
        elif n == 1092:
            t.assertTrue(all(superseq(w, got) for w in args))
            common = max(len(s) for s in subsets(a) if superseq(s, args[1]))
            t.assertEqual(len(got), sum(map(len, args)) - common)
            if expected is not None:
                t.assertEqual(len(got), len(expected))
            return
        elif n == 1093:
            data = [i for i, k in enumerate(a) for _ in range(k)]
            want = [
                min(data),
                max(data),
                sum(data) / len(data),
                median(data),
                Counter(data).most_common(1)[0][0],
            ]
            t.assertEqual(len(got), 5)
            for i, x in enumerate(got):
                t.assertAlmostEqual(x, want[i], delta=1e-6)
                if expected is not None:
                    t.assertAlmostEqual(x, expected[i], delta=1e-5)
            return
        elif n == 1094:
            want = all(
                sum(p for p, x, y in a if x <= i < y) <= args[1]
                for i in range(max(y for p, x, y in a))
            )
        elif n == 1096:
            want = sorted(expand(a))
        else:
            raise AssertionError(n)
    if n == 1002:
        got = sorted(got)
        if expected is not None:
            expected = sorted(expected)
    t.assertEqual(got, want, args)
    if expected is not None:
        t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def word(k, abc="abc"):
        return "".join(r.choices(abc, k=k))

    def arr(k, a, b):
        return [ri(a, b) for _ in range(k)]

    def sample_tree(m, a, b):
        p = tree(random_bst(r, m))
        for x in nodes(p):
            x.val = ri(a, b)
        return p

    def balanced(steps):
        s = ""
        for _ in range(steps):
            i = ri(0, len(s))
            s = s[:i] + "()" + s[i:]
        return s

    if n == 1006:
        for x in range(1, 151):
            yield [x]
    if n == 1027:
        for size in range(2, 6):
            for row in product(range(3), repeat=size):
                yield [list(row)]
    if n == 1036:
        for p, q in [([0, 0], [0, 1]), ([0, 0], [7, 7]), ([7, 7], [1, 1])]:
            yield [[[i, 4 - i] for i in range(5)], p, q]
    if n == 1040:
        for row in combinations(range(1, 10), 4):
            yield [list(row)]
    if n == 1044:
        for s in [
            "aaaaaa",
            "aaabaaaab",
            "aabbaabba",
            "abcxyzabcxyzabc",
            "aaaabbbb",
            "xy",
        ]:
            yield [s]
    if n == 1096:
        yield ["{ab,ab,ab}a{c,d}"]
        yield ["a{b,{a,c}}a{a,b}{b,c}"]
    for trial in range(72):
        m = ri(1, 9)
        if n == 1001:
            place = lambda: arr(2, 0, m - 1)
            yield [m, [place() for _ in range(12)], [place() for _ in range(14)]]
        elif n == 1002:
            yield [[word(ri(1, 10)) for _ in range(m)]]
        elif n == 1003:
            s = ""
            for _ in range(m):
                i = ri(0, len(s))
                s = s[:i] + "abc" + s[i:]
            yield [s if trial % 2 else word(3 * m)]
        elif n == 1004:
            yield [arr(m * 3, 0, 1), ri(0, m * 3)]
        elif n == 1005:
            yield [arr(m, -100, 100), ri(1, 20)]
        elif n == 1006:
            yield [ri(151, 10000)]
        elif n == 1007:
            k = ri(2, 8)
            x, y = arr(k, 1, 6), arr(k, 1, 6)
            if trial % 2:
                for i in range(k):
                    r.choice([x, y])[i] = 3
            yield [x, y]
        elif n == 1008:
            yield [[x.val for x in nodes(tree(random_bst(r, m)))]]
        elif n == 1009:
            yield [ri(0, 10**9 - 1) if trial else 0]
        elif n == 1010:
            yield [arr(m * 3, 1, 500)]
        elif n == 1011:
            yield [arr(m, 1, 500), ri(1, m)]
        elif n == 1012:
            yield [ri(1, 4500)]
        elif n == 1013:
            yield [arr(m + 2, -4, 4)]
        elif n == 1014:
            yield [arr(m + 1, 1, 1000)]
        elif n == 1015:
            yield [ri(1, 250)]
        elif n == 1016:
            yield [word(m * 4, "01"), ri(1, 30)]
        elif n == 1017:
            yield [ri(0, 10**9) if trial else 0]
        elif n == 1018:
            yield [arr(m * 4, 0, 1)]
        elif n == 1019:
            yield [arr(m * 2, 1, 8)]
        elif n == 1020:
            yield [[arr(m, 0, 1) for _ in range(ri(1, 9))]]
        elif n == 1021:
            yield [balanced(m)]
        elif n == 1022:
            yield [serialize(sample_tree(m, 0, 1))]
        elif n == 1023:
            pattern = word(m, "aBcD")
            qs = [word(ri(1, 12), "aBcdDe") for _ in range(10)]
            qs.append("".join(word(ri(0, 3)) + c for c in pattern))
            yield [qs, pattern]
        elif n == 1024:
            yield [[sorted(arr(2, 0, 10)) for _ in range(m)], ri(1, 10)]
        elif n == 1025:
            yield [ri(1, 150)]
        elif n == 1026:
            yield [serialize(sample_tree(m + 1, 0, 100000))]
        elif n == 1027:
            yield [arr(m + 1, 0, 10)]
        elif n == 1028:
            p = sample_tree(m, 1, 10**9)
            for q in nodes(p):
                if q.right and not q.left:
                    q.left, q.right = q.right, None
            yield [printdepth(p)]
        elif n == 1029:
            yield [[arr(2, 1, 1000) for _ in range(2 * ri(1, 6))]]
        elif n == 1030:
            k = ri(1, 10)
            yield [m, k, r.randrange(m), r.randrange(k)]
        elif n == 1031:
            k = m + 1
            x = ri(1, k - 1)
            yield [arr(k, 0, 20), x, ri(1, k - x)]
        elif n == 1032:
            words = [word(ri(1, 7)) for _ in range(m)]
            yield [
                ["StreamChecker"] + ["query"] * 50,
                [[words]] + [[c] for c in word(50)],
            ]
        elif n == 1033:
            yield r.sample(range(1, 13), 3)
        elif n == 1034:
            k = ri(1, 7)
            yield [
                [arr(k, 1, 3) for _ in range(m)],
                r.randrange(m),
                r.randrange(k),
                ri(1, 3),
            ]
        elif n == 1035:
            yield [arr(m, 1, 5), arr(ri(1, 15), 1, 5)]
        elif n == 1036:
            p, q, *walls = r.sample(list(product(range(6), repeat=2)), m + 2)

            def point(z):
                return [999999 - v if trial % 2 else v for v in z]

            yield [[point(w) for w in walls], point(p), point(q)]
        elif n == 1037:
            yield [[[ri(0, 8), ri(0, 8)] for _ in range(3)]]
        elif n == 1039:
            yield [arr(ri(3, 8), 1, 30)]
        elif n == 1040:
            yield [r.sample(range(1, 12), ri(3, 6))]
        elif n == 1041:
            yield [word(3 * m, "GLR")]
        elif n == 1042:
            pairs = list(combinations(range(1, m + 1), 2))
            r.shuffle(pairs)
            deg = Counter()
            edges = []
            for x, y in pairs:
                if deg[x] < 3 and deg[y] < 3 and ri(0, 1):
                    deg[x] += 1
                    deg[y] += 1
                    edges.append([x, y])
            yield [m, edges]
        elif n == 1043:
            yield [arr(m, 0, 100), ri(1, m)]
        elif n == 1044:
            yield [word(m + 1)]
        elif n == 1046:
            yield [arr(m, 1, 1000)]
        elif n == 1047:
            yield [word(3 * m)]
        elif n == 1048:
            yield [[word(ri(1, 5), "ab") for _ in range(m * 2)]]
        elif n == 1049:
            yield [arr(ri(1, 6), 1, 50)]
        elif n == 1051:
            yield [arr(m, 1, 100)]
        elif n == 1052:
            yield [arr(m, 0, 1000), arr(m, 0, 1), ri(1, m)]
        elif n == 1053:
            yield [arr(m, 1, 5)]
        elif n == 1061:
            yield [word(m, "abcde"), word(m, "abcde"), word(m * 2, "abcdef")]
        elif n == 1071:
            w = word(m, "ABC")
            yield [w * ri(1, 6), w * ri(1, 6) if trial % 2 else word(m, "ABC")]
        elif n == 1072:
            yield [[arr(m, 0, 1) for _ in range(ri(1, 8))]]
        elif n == 1073:
            yield [[1] + arr(ri(1, 20), 0, 1) for _ in range(2)]
        elif n == 1074:
            k = ri(1, 6)
            yield [[arr(m, -3, 3) for _ in range(k)], ri(-7, 7)]
        elif n == 1078:
            words = list(word(m * 4))
            i = ri(0, len(words) - 3)
            yield [" ".join(words), words[i], words[i + 1]]
        elif n == 1079:
            yield [word(ri(1, 7), "ABCD")]
        elif n == 1080:
            yield [serialize(sample_tree(m, -25, 25)), ri(-40, 40)]
        elif n == 1081:
            yield [word(m + 3, "abcde")]
        elif n == 1089:
            yield [arr(m * 3, 0, 3)]
        elif n == 1090:
            yield [arr(m, 0, 100), arr(m, 0, 3), ri(1, m), ri(1, m)]
        elif n == 1091:
            a = [arr(m, 0, 1) for _ in range(m)]
            if trial % 3:
                a[0][0] = a[-1][-1] = 0
            yield [a]
        elif n == 1092:
            yield [word(m), word(ri(1, 10))]
        elif n == 1093:
            counts = [0] * 256
            for i in r.sample(range(256), m):
                counts[i] = ri(1, 10)
            counts[ri(0, 255)] = 11
            yield [counts]
        elif n == 1094:
            yield [
                [[ri(1, 10)] + sorted(r.sample(range(30), 2)) for _ in range(m)],
                ri(1, 45),
            ]
        elif n == 1096:
            a, b, c, d = [word(ri(1, 3)) for _ in range(4)]
            yield [
                "{" + a + ",{" + b + "," + c + "}}{" + d + "," + a + b + "}" + word(m)
            ]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
        1011,
        1012,
        1013,
        1014,
        1015,
        1016,
        1017,
        1018,
        1019,
        1020,
        1021,
        1022,
        1023,
        1024,
        1025,
        1026,
        1027,
        1028,
        1029,
        1030,
        1031,
        1032,
        1033,
        1034,
        1035,
        1036,
        1037,
        1039,
        1040,
        1041,
        1042,
        1043,
        1044,
        1046,
        1047,
        1048,
        1049,
        1051,
        1052,
        1053,
        1061,
        1071,
        1072,
        1073,
        1074,
        1078,
        1079,
        1080,
        1081,
        1089,
        1090,
        1091,
        1092,
        1093,
        1094,
        1096,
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
