"""Check CN examples and independent oracles for 901 to 1000."""

import sys, unittest, random, math, re
from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations, product, groupby
from pathlib import Path
from functools import lru_cache

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode
from test_lcr_a import random_bst
from test_core import serialize

BATCH = Batch("tenth", dict(TreeNode=TreeNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


def segments(a):
    return (a[i:j] for i in range(len(a)) for j in range(i + 1, len(a) + 1))


def blocks(cells, dirs=DIRS):
    cells = set(cells)
    while cells:
        q = [cells.pop()]
        for x, y in q:
            for u, v in dirs:
                z = x + u, y + v
                if z in cells:
                    cells.remove(z)
                    q.append(z)
        yield q


def design(t, n, fn, ops, vals):
    obj = fn(*deepcopy(vals[0]))
    prices = []
    entries = []
    output = [None]
    for method, row in zip(ops[1:], vals[1:], strict=True):
        got = getattr(obj, method)(*row)
        if n == 901:
            prices.append(row[0])
            j = len(prices) - 1
            while j >= 0 and prices[j] <= row[0]:
                j -= 1
            value = len(prices) - 1 - j
        elif n == 911:
            choices = [p for p, ts in zip(*vals[0]) if ts <= row[0]]
            value = max(reversed(choices), key=choices.count)
        elif method == "set":
            entries.append(row)
            value = None
        else:
            value = next(
                (v for k, v, ts in reversed(entries) if k == row[0] and ts <= row[1]),
                "",
            )
        t.assertEqual(got, value, (method, row))
        output.append(got)
    return output


def cat_game(g):
    states = list(product(range(len(g)), range(1, len(g)), [1, 2]))
    result = {(x, y, t): 1 if x == 0 else 2 if x == y else 0 for x, y, t in states}
    while True:
        newer = dict(result)
        for x, y, t in states:
            if result[x, y, t]:
                continue
            options = (
                [result[z, y, 2] for z in g[x]]
                if t == 1
                else [result[x, z, 1] for z in g[y] if z]
            )
            if t in options:
                newer[x, y, t] = t
            elif all(v == 3 - t for v in options):
                newer[x, y, t] = 3 - t
        if newer == result:
            return result[1, 2, 1]
        result = newer


def ladders(board):
    m = len(board)

    def land(k):
        row, col = divmod(k - 1, m)
        v = board[m - 1 - row][m - col - 1 if row % 2 else col]
        return v if v != -1 else k

    dist = {1: 0}
    for _ in range(m * m):
        before = dist.copy()
        for i, d in before.items():
            for j in range(i + 1, min(i + 7, m * m + 1)):
                v = land(j)
                dist[v] = min(dist.get(v, m * m), d + 1)
        if dist == before:
            break
    return dist.get(m * m, -1)


def parts(a):
    def equal(i, j):
        s = "".join(map(str, a))
        return int(s[: i + 1], 2) == int(s[i + 1 : j], 2) == int(s[j:], 2)

    return [
        [i, j] for i in range(len(a) - 2) for j in range(i + 2, len(a)) if equal(i, j)
    ]


def shortest(a):
    def join(p):
        s = ""
        for w in p:
            if w in s:
                continue
            i = next(i for i in range(len(s) + 1) if w.startswith(s[i:]))
            s = s[:i] + w
        return len(s)

    return min(map(join, permutations(a)))


def weight_cost(x, v):
    @lru_cache(None)
    def d(t):
        if t == 0:
            return 0
        if t < x:
            return min(2 * t, 1 + 2 * (x - t))
        p, i = x, 1
        while p * x <= t:
            p *= x
            i += 1
        q, r = divmod(t, p)
        ans = i * q + d(r)
        if p - r < t:
            ans = min(ans, (q + 1) * i + d(p - r))
        if x * p - t < t:
            ans = min(ans, i + 1 + d(x * p - t))
        return ans

    return d(v) - 1


def area_four(row, parallel):
    def d(a, b):
        return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

    a = row[0]
    for b, c, r in permutations(row[1:]):
        if any(a[i] + r[i] != b[i] + c[i] for i in range(2)):
            continue
        if d(a, b) + d(a, c) != d(a, r):
            continue
        if parallel and a[0] != b[0] and a[1] != b[1]:
            continue
        yield math.isqrt(d(a, b) * d(a, c))


def count_regions(grid):
    cells = set()
    for i, row in enumerate(grid):
        for j, c in enumerate(row):
            for u, v in product(range(3), repeat=2):
                if (c == "/" and u + v == 2) or (c == "\\" and u == v):
                    continue
                cells.add((3 * i + u, 3 * j + v))
    return len(list(blocks(cells)))


def prison(row, n):
    s = tuple(row)
    seen = {}
    values = []
    while s not in seen:
        seen[s] = len(values)
        values.append(s)
        s = tuple(int(0 < i < 7 and s[i - 1] == s[i + 1]) for i in range(8))
    if n >= len(values):
        n = seen[s] + (n - seen[s]) % (len(values) - seen[s])
    return list(values[n])


def max_tree(xs):
    if not xs:
        return None
    top = max(xs)
    i = xs.index(top)
    return TreeNode(top, max_tree(xs[:i]), max_tree(xs[i + 1 :]))


def check_tree(t, n, fn, args, expected):
    root = tree(args[0])
    all_nodes = nodes(root)
    if n == 938:
        want = sum(p.val for p in all_nodes if args[1] <= p.val <= args[2])
        got = fn(root, *args[1:])
    elif n == 951:

        def key(p):
            if not p:
                return ()
            return (p.val, tuple(sorted([key(p.left), key(p.right)])))

        other = tree(args[1])
        want = key(root) == key(other)
        got = fn(root, other)
    elif n == 958:

        def positions(p, i):
            return (
                [i] + positions(p.left, i * 2) + positions(p.right, i * 2 + 1)
                if p
                else []
            )

        want = max(positions(root, 1)) == len(all_nodes)
        got = fn(root)
    elif n == 965:
        want = len({p.val for p in all_nodes}) == 1
        got = fn(root)
    elif n == 968:

        def valid(chosen):
            covered = set(chosen)
            for p in all_nodes:
                if p in chosen:
                    covered.update([p.left, p.right])
                if p.left in chosen or p.right in chosen:
                    covered.add(p)
            return set(all_nodes) <= covered

        want = next(len(sub) for sub in subsets(all_nodes) if valid(sub))
        got = fn(root)
    elif n == 971:
        goal = args[1]

        def pre(p, s):
            if not p:
                return []
            x, y = (p.right, p.left) if p.val in s else (p.left, p.right)
            return [p.val] + pre(x, s) + pre(y, s)

        best = next(
            (
                len(s)
                for s in subsets([p.val for p in all_nodes if p.left and p.right])
                if pre(root, s) == goal
            ),
            None,
        )
        got = fn(tree(args[0]), goal[:])
        if best is None:
            t.assertEqual(got, [-1])
        else:
            t.assertEqual(len(got), best)
            t.assertEqual(pre(root, got), goal)
        if expected is not None:
            t.assertCountEqual(got, expected)
        return
    elif n == 979:
        want = sum(abs(sum(x.val - 1 for x in nodes(p))) for p in all_nodes)
        got = fn(root)
    elif n == 987:
        positions = []

        def walk(p, r, c):
            if not p:
                return
            positions.append((c, r, p.val))
            walk(p.left, r + 1, c - 1)
            walk(p.right, r + 1, c + 1)

        walk(root, 0, 0)
        want = [
            [v for _, _, v in g]
            for _, g in groupby(sorted(positions), key=lambda x: x[0])
        ]
        got = fn(root)
    elif n == 988:

        def visit(p, s):
            s = chr(97 + p.val) + s
            if p.left:
                yield from visit(p.left, s)
            if p.right:
                yield from visit(p.right, s)
            if not p.left and not p.right:
                yield s

        want = min(visit(root, ""))
        got = fn(root)
    elif n == 993:
        info = {}

        def walk(p, parent, d):
            if p:
                info[p.val] = (d, parent)
                walk(p.left, p, d + 1)
                walk(p.right, p, d + 1)

        walk(root, None, 0)
        (d, x), (e, y) = map(info.get, args[1:])
        want = d == e and x != y
        got = fn(root, *args[1:])
    elif n == 998:
        seq = [p.val for p in nodes(root, "in")] + [args[1]]
        want = serialize(max_tree(seq))
        got = serialize(fn(root, args[1]))
    else:
        raise AssertionError(n)
    t.assertEqual(got, want)
    if expected is not None:
        t.assertEqual(got, expected)


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (938, 951, 958, 965, 968, 971, 979, 987, 988, 993, 998):
        return check_tree(t, n, fn, args, expected)
    if n in (901, 911, 981):
        got = want = design(t, n, fn, *args)
    else:
        got = fn(*deepcopy(args))
        if n == 902:
            if args[1] < 10000:
                want = sum(set(str(x)) <= set(a) for x in range(1, args[1] + 1))
            else:
                s = str(args[1])

                @lru_cache(None)
                def dfs(i, zero, tight):
                    if i == len(s):
                        return int(not zero)
                    return sum(
                        dfs(i + 1, zero and c == "0", tight and s[i] == c)
                        for c in (["0"] if zero else []) + a
                        if not tight or c <= s[i]
                    )

                want = dfs(0, True, True)
        elif n == 903:
            want = sum(
                all((x < y) == (c == "I") for x, y, c in zip(p, p[1:], a))
                for p in permutations(range(len(a) + 1))
            )
        elif n == 904:
            want = max(len(b) for b in segments(a) if len(set(b)) <= 2)
        elif n in (905, 922):
            t.assertCountEqual(got, a)
            parity = [x % 2 for x in got]
            t.assertEqual(
                parity, sorted(parity) if n == 905 else [i % 2 for i in range(len(a))]
            )
            return
        elif n == 906:
            p = lambda k: str(k) == str(k)[::-1]
            want = sum(
                p(i) and p(i * i)
                for i in range(math.isqrt(int(a) - 1) + 1, math.isqrt(int(args[1])) + 1)
            )
        elif n == 908:
            want = min(
                max(s) - min(s)
                for s in product(*(range(x - args[1], x + args[1] + 1) for x in a))
            )
        elif n == 909:
            want = ladders(a)
        elif n == 910:
            want = min(
                max(s) - min(s)
                for s in product(*((x - args[1], x + args[1]) for x in a))
            )
        elif n == 912:
            want = sorted(a)
        elif n == 913:
            want = cat_game(a)
        elif n == 914:
            want = any(
                all(v % k == 0 for v in Counter(a).values())
                for k in range(2, len(a) + 1)
            )
        elif n == 915:
            want = next(i for i in range(1, len(a)) if max(a[:i]) <= min(a[i:]))
        elif n == 916:
            want = sorted(
                w for w in a if all(not Counter(s) - Counter(w) for s in args[1])
            )
        elif n == 917:
            it = iter([c for c in reversed(a) if c.isalpha()])
            want = "".join(next(it) if c.isalpha() else c for c in a)
        elif n == 918:
            want = max(
                sum((a + a)[i : i + k])
                for i in range(len(a))
                for k in range(1, len(a) + 1)
            )
        elif n == 920:
            _, m, k = args
            want = sum(
                len(set(p)) == a
                and all(p[i] not in p[max(0, i - k) : i] for i in range(m))
                for p in product(range(a), repeat=m)
            )
        elif n == 921:
            want = a
            while "()" in want:
                want = want.replace("()", "")
            want = len(want)
        elif n == 923:
            want = sum(sum(tri) == args[1] for tri in combinations(a, 3))
        elif n == 925:

            def groups(s):
                return [(x, len(list(ys))) for x, ys in groupby(s)]

            p, q = map(groups, args)
            want = len(p) == len(q) and all(
                x == y and i <= j for (x, i), (y, j) in zip(p, q)
            )
        elif n == 927:
            valid = parts(a)
            t.assertIn(got, valid or [[-1, -1]])
            if expected is not None:
                t.assertIn(expected, valid or [[-1, -1]])
            return
        elif n == 929:
            converted = set()
            for x in a:
                first, second = x.split("@")
                converted.add(re.sub(r"\+.*|\.", "", first) + "@" + second)
            want = len(converted)
        elif n == 930:
            want = sum(sum(b) == args[1] for b in segments(a))
        elif n == 931:

            def solve(i, j):
                if i == len(a) - 1:
                    return a[i][j]
                return a[i][j] + min(
                    solve(i + 1, k) for k in range(len(a)) if abs(k - j) <= 1
                )

            want = min(solve(0, j) for j in range(len(a)))
        elif n == 934:
            x, y = blocks(
                (i, j) for i, row in enumerate(a) for j, b in enumerate(row) if b
            )
            want = min(abs(i - u) + abs(j - v) - 1 for i, j in x for u, v in y)
        elif n == 935:
            nbr = [
                [4, 6],
                [6, 8],
                [7, 9],
                [4, 8],
                [0, 3, 9],
                [],
                [0, 1, 7],
                [2, 6],
                [1, 3],
                [2, 4],
            ]
            dp = [1] * 10
            for _ in range(a - 1):
                dp = [sum(dp[j] for j in xs) % 1000000007 for xs in nbr]
            want = sum(dp) % 1000000007
        elif n in (939, 963):
            want = min(
                (v for pts in combinations(a, 4) for v in area_four(pts, n == 939)),
                default=0,
            )
        elif n == 940:
            want = len(set(subsets(a))) - 1
        elif n == 941:
            want = any(
                all(
                    a[i] < a[i + 1] if i < peak else a[i] > a[i + 1]
                    for i in range(len(a) - 1)
                )
                for peak in range(1, len(a) - 1)
            )
        elif n == 942:
            t.assertCountEqual(got, range(len(a) + 1))
            t.assertEqual(
                "".join("I" if i < j else "D" for i, j in zip(got, got[1:])), a
            )
            return
        elif n == 943:
            t.assertTrue(all(w in got for w in a))
            t.assertEqual(len(got), shortest(a))
            if expected is not None:
                t.assertEqual(len(got), len(expected))
            return
        elif n == 944:
            want = sum(list(col) != sorted(col) for col in zip(*a))
        elif n == 945:
            taken = set()
            want = 0
            for x in a:
                while x in taken:
                    x += 1
                    want += 1
                taken.add(x)

        elif n in (947, 952):

            def adjacent(u, v):
                if n == 947:
                    return a[u][0] == a[v][0] or a[u][1] == a[v][1]
                return math.gcd(a[u], a[v]) > 1

            left = set(range(len(a)))
            sizes = []
            while left:
                queue = [left.pop()]
                for i in queue:
                    seen = {j for j in left if adjacent(i, j)}
                    queue.extend(seen)
                    left -= seen
                sizes.append(len(queue))
            want = len(a) - len(sizes) if n == 947 else max(sizes)
        elif n == 948:

            @lru_cache(None)
            def score(p, d, seq):
                best = d
                for i, x in enumerate(seq):
                    rest = seq[:i] + seq[i + 1 :]
                    if p >= x:
                        best = max(best, score(p - x, d + 1, rest))
                    if d:
                        best = max(best, score(p + x, d - 1, rest))
                return best

            want = score(args[1], 0, tuple(a))
        elif n == 949:
            want = next(
                (
                    f"{i // 60:02d}:{i % 60:02d}"
                    for i in range(1439, -1, -1)
                    if sorted(map(int, f"{i // 60:02d}{i % 60:02d}")) == sorted(a)
                ),
                "",
            )
        elif n == 950:
            t.assertCountEqual(got, a)
            b = list(got)
            revealed = []
            while b:
                revealed.append(b.pop(0))
                if b:
                    b.append(b.pop(0))
            t.assertEqual(revealed, sorted(a))
            want = got
        elif n == 954:

            @lru_cache(None)
            def paired(row):
                if not row:
                    return True
                return any(
                    (row[i] == 2 * row[0] or row[0] == 2 * row[i])
                    and paired(row[1:i] + row[i + 1 :])
                    for i in range(1, len(row))
                )

            want = paired(tuple(a))
        elif n in (955, 960):

            def ok(indices):
                words = [[s[i] for i in indices] for s in a]
                return (
                    words == sorted(words)
                    if n == 955
                    else all(w == sorted(w) for w in words)
                )

            want = len(a[0]) - max(len(s) for s in subsets(range(len(a[0]))) if ok(s))
        elif n == 956:

            def valid(b):
                left = right = 0
                for x, i in zip(a, b):
                    if i == 1:
                        left += x
                    if i == 2:
                        right += x
                return left if left == right else 0

            want = max(valid(b) for b in product(range(3), repeat=len(a)))
        elif n == 957:
            want = prison(*args)
        elif n == 959:
            want = count_regions(a)
        elif n == 961:
            want = Counter(a).most_common(1)[0][0]
        elif n == 962:
            want = max(
                (j - i for i, j in combinations(range(len(a)), 2) if a[i] <= a[j]),
                default=0,
            )
        elif n == 964:
            want = weight_cost(*args)
        elif n == 966:
            mask = lambda w: re.sub("[aeiou]", "?", w.lower())

            def spell(q):
                if q in a:
                    return q
                for op in (str.lower, mask):
                    for w in a:
                        if op(w) == op(q):
                            return w
                return ""

            want = [spell(q) for q in args[1]]
        elif n == 970:
            _, b, limit = args
            want = sorted(
                {
                    a**i + b**j
                    for i, j in product(range(21), repeat=2)
                    if a**i + b**j <= limit
                }
            )
        elif n == 972:
            from decimal import Decimal

            def expansion(s):
                plain, _, period = s.partition("(")
                if period:
                    plain += period[:-1] * 22
                return Decimal(plain).quantize(Decimal("0.0000000000000001"))

            want = expansion(a) == expansion(args[1])
        elif n == 973:
            dist = lambda v: v[0] ** 2 + v[1] ** 2
            t.assertFalse(Counter(map(tuple, got)) - Counter(map(tuple, a)))
            t.assertEqual(sorted(map(dist, got)), sorted(map(dist, a))[: args[1]])
            return
        elif n == 974:
            want = sum(sum(b) % args[1] == 0 for b in segments(a))
        elif n == 975:

            def good(i):
                sign = 1
                while i < len(a) - 1:
                    possible = [
                        j for j in range(i + 1, len(a)) if (a[j] - a[i]) * sign >= 0
                    ]
                    if not possible:
                        return False
                    i = min(possible, key=lambda j: sign * a[j])
                    sign = -sign
                return True

            want = sum(good(i) for i in range(len(a)))
        elif n == 976:
            want = max(
                (sum(b) for b in combinations(a, 3) if 2 * max(b) < sum(b)), default=0
            )
        elif n == 977:
            want = sorted(x * x for x in a)
        elif n == 978:

            def ok(b):
                for sign in (-1, 1):
                    if all(
                        (x - y) * sign * (-1) ** i > 0
                        for i, (x, y) in enumerate(zip(b, b[1:]))
                    ):
                        return True
                return False

            want = max(len(b) for b in segments(a) if ok(b))
        elif n == 980:
            left = {
                (i, j) for i, row in enumerate(a) for j, v in enumerate(row) if v != -1
            }
            src = next(p for p in left if a[p[0]][p[1]] == 1)
            dst = next(p for p in left if a[p[0]][p[1]] == 2)

            def walk(p, remain):
                if p == dst:
                    return int(not remain)
                return sum(
                    walk(v, remain - {v})
                    for v in remain
                    if abs(p[0] - v[0]) + abs(p[1] - v[1]) == 1
                )

            want = walk(src, left - {src})
        elif n == 982:
            want = sum(x & y & z == 0 for x, y, z in product(a, repeat=3))
        elif n == 983:

            @lru_cache(None)
            def tickets(i):
                if i == len(a):
                    return 0
                return min(
                    cost
                    + tickets(
                        next(
                            (j for j in range(i + 1, len(a)) if a[j] >= a[i] + k),
                            len(a),
                        )
                    )
                    for k, cost in zip([1, 7, 30], args[1])
                )

            want = tickets(0)
        elif n == 985:
            nums = a[:]
            want = []
            for v, i in args[1]:
                nums[i] += v
                want.append(sum(x for x in nums if not x % 2))
        elif n == 986:
            want = [
                [max(x, u), min(y, v)]
                for x, y in a
                for u, v in args[1]
                if max(x, u) <= min(y, v)
            ]
        elif n == 989:
            want = list(map(int, str(int("".join(map(str, a))) + args[1])))
        elif n == 990:
            letters = {s[0] for s in a} | {s[-1] for s in a}
            groups = {x: {x} for x in letters}
            for x, sign, _, y in a:
                if sign == "=":
                    union = groups[x] | groups[y]
                    for v in union:
                        groups[v] = union
            want = all(y not in groups[x] for x, sign, _, y in a if sign == "!")
        elif n == 991:
            dest = args[1]
            queue = [(a, 0)]
            seen = {a}
            for x, d in queue:
                if x == dest:
                    want = d
                    break
                for z in (x * 2, x - 1):
                    if 0 < z <= 2 * max(a, dest) and z not in seen:
                        seen.add(z)
                        queue.append((z, d + 1))
        elif n == 992:
            want = sum(len(set(b)) == args[1] for b in segments(a))
        elif n == 995:
            k = args[1]

            def solved(flips):
                nums = a[:]
                for i in flips:
                    for j in range(i, i + k):
                        nums[j] ^= 1
                return all(nums)

            want = next(
                (len(s) for s in subsets(range(len(a) - k + 1)) if solved(s)), -1
            )
        elif n == 996:
            want = sum(
                all(math.isqrt(x + y) ** 2 == x + y for x, y in zip(p, p[1:]))
                for p in set(permutations(a))
            )
        elif n == 997:
            want = next(
                (
                    i
                    for i in range(1, a + 1)
                    if not any(x == i for x, y in args[1])
                    and all([j, i] in args[1] for j in range(1, a + 1) if i != j)
                ),
                -1,
            )
        elif n == 999:
            i, j = next(
                (i, j) for i, row in enumerate(a) for j, c in enumerate(row) if c == "R"
            )

            def available(row):
                return row.replace(".", "").startswith("p")

            h = "".join(a[i])
            v = "".join(row[j] for row in a)
            want = sum(
                available(s) for s in (h[:j][::-1], h[j + 1 :], v[:i][::-1], v[i + 1 :])
            )
        elif n == 1000:
            k = args[1]

            @lru_cache(None)
            def merge(row):
                if len(row) == 1:
                    return 0
                return min(
                    (
                        sum(row[i : i + k])
                        + merge(row[:i] + (sum(row[i : i + k]),) + row[i + k :])
                        for i in range(len(row) - k + 1)
                    ),
                    default=math.inf,
                )

            v = merge(tuple(a))
            want = v if v < math.inf else -1
        else:
            raise AssertionError(n)
    if n in (916, 970):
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

    def coords(k):
        return [list(p) for p in r.sample(list(product(range(5), repeat=2)), k)]

    def sample_tree(m, values=None):
        p = tree(random_bst(r, m))
        for v, x in zip(
            nodes(p), values if values is not None else r.sample(range(1, m + 1), m)
        ):
            v.val = x
        return p

    if n == 972:
        yield ["0.(9)", "1"]
        yield ["0.(09)", "0.(0909)"]
        yield ["9.99(9)", "10."]
        yield ["0.1(0)", "0.1000"]
        yield ["0.1(0111)", "0.1011(1101)"]
    if n == 964:
        for x in range(2, 15):
            for t in range(1, 110):
                yield [x, t]
    if n == 906:
        for v in [1, 4, 9, 121, 484, 10201, 12321, 14641, 40804]:
            yield [str(v), str(v)]
            yield [str(v + 1), str(v + 10)]
    if n == 943:
        yield [["abc", "bca", "cab"]]
        yield [["abcdef", "dec", "efg", "xyza"]]
    for trial in range(75):
        m = ri(1, 9)
        if n == 901:
            yield [
                ["StockSpanner"] + ["next"] * 35,
                [[]] + [[ri(1, 20)] for _ in range(35)],
            ]
        elif n == 902:
            yield [sorted(r.sample("123456789", m)), ri(1, 2000)]
        elif n == 903:
            yield [word(ri(1, 6), "ID")]
        elif n == 904:
            yield [arr(m, 0, m - 1)]
        elif n == 905:
            yield [arr(m, 0, 50)]
        elif n == 906:
            x, y = sorted(arr(2, 1, 10**7))
            yield [str(x), str(y)]
        elif n == 908:
            yield [arr(ri(1, 5), 0, 10), ri(0, 2)]
        elif n == 909:
            k = ri(2, 7)
            grid = [
                [ri(1, k * k) if ri(0, 4) == 0 else -1 for j in range(k)]
                for i in range(k)
            ]
            grid[-1][0] = grid[0][k - 1 if k % 2 else 0] = -1
            yield [grid]
        elif n == 910:
            yield [arr(m, 0, 60), ri(0, 20)]
        elif n == 911:
            p = arr(m * 3, 0, m - 1)
            times = sorted(r.sample(range(100), len(p)))
            yield [
                ["TopVotedCandidate"] + ["q"] * 30,
                [[p, times]] + [[ri(times[0], 105)] for _ in range(30)],
            ]
        elif n == 912:
            yield [arr(m * 7, -15, 15)]
        elif n == 913:
            k = ri(3, 7)
            graph = [set() for _ in range(k)]
            for i, j in combinations(range(k), 2):
                if i + 1 == j or ri(0, 4) == 0:
                    graph[i].add(j)
                    graph[j].add(i)
            if trial % 3 and k >= 4:
                graph[1].remove(0)
                graph[0].remove(1)
                z = ri(2, k - 1)
                graph[0].add(z)
                graph[z].add(0)
            yield [[sorted(s) for s in graph]]
        elif n == 914:
            yield [arr(m, 0, 6) * ri(1, 4)]
        elif n == 915:
            a = arr(m, 0, 30)
            yield [a + [max(a) + ri(0, 6)]]
        elif n == 916:
            yield [
                sorted({word(ri(1, 10)) for _ in range(12)}),
                [word(ri(1, 4)) for _ in range(m)],
            ]
        elif n == 917:
            yield [word(m * 3, "amZE1?!8-")]
        elif n == 918:
            yield [arr(m * 2, -20, 20)]
        elif n == 920:
            k = ri(1, 4)
            yield [k, ri(k, 6), ri(0, k - 1)]
        elif n == 921:
            yield [word(m * 3, "()")]
        elif n == 922:
            a = [2 * ri(0, 100) + (i % 2) for i in range(2 * m)]
            r.shuffle(a)
            yield [a]
        elif n == 923:
            yield [arr(m + 2, 0, 8), ri(0, 24)]
        elif n == 925:
            s = word(m)
            yield [s, "".join(c * ri(1, 3) for c in s) if trial % 2 else word(m)]
        elif n == 927:
            yield [arr(m + 2, 0, 1)]
        elif n == 929:
            yield [
                [
                    word(1) + word(ri(1, 6), "ab.+") + "@" + word(1, "ab") + ".com"
                    for _ in range(m)
                ]
            ]
        elif n == 930:
            yield [arr(m, 0, 1), ri(0, m)]
        elif n == 931:
            k = ri(1, 6)
            yield [[arr(k, -20, 20) for _ in range(k)]]
        elif n == 934:
            k = ri(2, 6)
            while True:
                g = [arr(k, 0, 1) for _ in range(k)]
                if (
                    len(
                        list(
                            blocks(
                                (i, j)
                                for i, row in enumerate(g)
                                for j, x in enumerate(row)
                                if x
                            )
                        )
                    )
                    == 2
                ):
                    break
            yield [g]
        elif n == 935:
            yield [ri(1, 95)]
        elif n == 938:
            b = random_bst(r, m + 1)
            yield [b, *sorted(r.sample([x for x in b if x is not None], 2))]
        elif n in (939, 963):
            yield [coords(m + 1)]
        elif n == 940:
            yield [word(m)]
        elif n == 941:
            yield [arr(m, 0, 8)]
        elif n == 942:
            yield [word(m, "ID")]
        elif n == 943:
            all_words = ["".join(xs) for xs in product("abc", repeat=3)]
            yield [r.sample(all_words, ri(1, 6))]
        elif n in (944, 955, 960):
            yield [[word(m) for _ in range(ri(1, 7))]]
        elif n == 945:
            yield [arr(3 * m, 0, 12)]
        elif n == 947:
            yield [coords(m)]
        elif n == 948:
            yield [arr(ri(0, 6), 0, 40), ri(0, 100)]
        elif n == 949:
            yield [arr(4, 0, 9)]
        elif n == 950:
            yield [r.sample(range(1, 300), m)]
        elif n == 951:
            p = sample_tree(m)
            old = serialize(p)
            for q in nodes(p):
                if ri(0, 1):
                    q.left, q.right = q.right, q.left
            yield [old, serialize(p) if trial % 2 else serialize(sample_tree(ri(1, 9)))]
        elif n == 952:
            yield [r.sample(range(1, 110), m + 4)]
        elif n == 954:
            if trial % 2:
                a = arr(ri(0, 4), -4, 4)
                a.extend([x * 2 for x in a])
                r.shuffle(a)
            else:
                a = arr(2 * ri(0, 5), -4, 4)
            yield [a]
        elif n == 956:
            yield [arr(ri(0, 7), 1, 10)]
        elif n == 957:
            yield [arr(8, 0, 1), ri(1, 10**9)]
        elif n == 958:
            yield [serialize(sample_tree(m)) if trial % 2 else list(range(1, m + 1))]
        elif n == 959:
            yield [[word(m, "\\/ ") for _ in range(m)]]
        elif n == 961:
            k = m + 1
            a = r.sample(range(100), k + 1)
            a.extend([a[0]] * (k - 1))
            r.shuffle(a)
            yield [a]
        elif n == 962:
            yield [arr(m + 1, 0, 10)]
        elif n == 964:
            yield [ri(2, 15), ri(50, 2 * 10**5)]
        elif n == 965:
            yield [serialize(sample_tree(m, arr(m, 0, 1) if trial % 2 else [9] * m))]
        elif n == 966:
            data = [word(ri(1, 4), "aEabCi") for _ in range(m)]
            yield [
                data,
                data
                + [w.swapcase() for w in data]
                + [word(ri(1, 4), "aEboCI") for _ in range(10)],
            ]
        elif n == 968:
            yield [serialize(sample_tree(m, [0] * m))]
        elif n == 970:
            yield [ri(1, 10), ri(1, 10), ri(0, 400)]
        elif n == 971:
            p = sample_tree(m)
            a = serialize(p)
            for v in nodes(p):
                if ri(0, 1):
                    v.left, v.right = v.right, v.left
            goal = [x.val for x in nodes(p)]
            if trial % 3 == 0:
                r.shuffle(goal)
            yield [a, goal]
        elif n == 972:
            s = str(ri(0, 10)) + "."
            d = word(ri(1, 2), "01239")
            yield [
                s + "(" + d + ")",
                s + d + "(" + d + ")" if trial % 2 else s + word(ri(1, 4), "01239"),
            ]
        elif n == 973:
            p = coords(m)
            choices = sorted(x * x + y * y for x, y in p)
            k = r.choice(
                [i for i in range(1, m + 1) if i == m or choices[i - 1] != choices[i]]
            )
            yield [p, k]
        elif n == 974:
            yield [arr(m * 3, -12, 12), ri(2, 10)]
        elif n == 975:
            yield [arr(m * 2, 0, 7)]
        elif n == 976:
            yield [arr(m + 2, 1, 30)]
        elif n == 977:
            yield [sorted(arr(m, -18, 18))]
        elif n == 978:
            yield [arr(m * 2, 0, 8)]
        elif n == 979:
            coins = [0] * m
            for i in range(m):
                coins[r.randrange(m)] += 1
            yield [serialize(sample_tree(m, coins))]
        elif n == 980:
            k = ri(2, 4)
            a = r.choices([0, -1], weights=[4, 1], k=k * 3 - 2) + [1, 2]
            r.shuffle(a)
            yield [[a[i : i + k] for i in range(0, len(a), k)]]
        elif n == 981:
            ops = ["TimeMap"]
            data = [[]]
            for i in range(1, 42):
                key = word(1)
                if ri(0, 1):
                    ops.append("set")
                    data.append([key, word(4), i * 2])
                else:
                    ops.append("get")
                    data.append([key, ri(1, 90)])
            yield [ops, data]
        elif n == 982:
            yield [arr(m, 0, 255)]
        elif n == 983:
            yield [sorted(r.sample(range(1, 366), m * 4)), arr(3, 1, 50)]
        elif n == 985:
            yield [arr(m, -5, 5), [[ri(-6, 6), r.randrange(m)] for _ in range(12)]]
        elif n == 986:

            def intervals(k):
                a = sorted(r.sample(range(1, 51), 2 * k))
                return [a[i : i + 2] for i in range(0, 2 * k, 2)]

            yield [intervals(m), intervals(ri(0, 8))]
        elif n in (987, 988):
            yield [serialize(sample_tree(m, arr(m, 0, 5)))]
        elif n == 989:
            yield [[ri(1, 9)] + arr(m, 0, 9), ri(1, 10000)]
        elif n == 990:
            yield [
                [
                    word(1, "abcd") + r.choice(["==", "!="]) + word(1, "abcd")
                    for _ in range(m)
                ]
            ]
        elif n == 991:
            yield arr(2, 1, 200)
        elif n == 992:
            yield [arr(m, 1, m), ri(1, m)]
        elif n == 993:
            yield [serialize(sample_tree(m + 1)), *r.sample(range(1, m + 2), 2)]
        elif n == 995:
            yield [arr(m, 0, 1), ri(1, m)]
        elif n == 996:
            yield [arr(ri(1, 7), 0, 12)]
        elif n == 997:
            yield [
                m,
                [[i, j] for i, j in permutations(range(1, m + 1), 2) if ri(0, 4) == 0],
            ]
        elif n == 998:
            a = r.sample(range(1, 101), m + 1)
            yield [serialize(max_tree(a[:-1])), a[-1]]
        elif n == 999:
            board = [list(word(8, "..pB.")) for _ in range(8)]
            board[ri(0, 7)][ri(0, 7)] = "R"
            yield [board]
        elif n == 1000:
            yield [arr(ri(1, 8), 1, 30), ri(2, 6)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        901,
        902,
        903,
        904,
        905,
        906,
        908,
        909,
        910,
        911,
        912,
        913,
        914,
        915,
        916,
        917,
        918,
        920,
        921,
        922,
        923,
        925,
        927,
        929,
        930,
        931,
        934,
        935,
        938,
        939,
        940,
        941,
        942,
        943,
        944,
        945,
        947,
        948,
        949,
        950,
        951,
        952,
        954,
        955,
        956,
        957,
        958,
        959,
        960,
        961,
        962,
        963,
        964,
        965,
        966,
        968,
        970,
        971,
        972,
        973,
        974,
        975,
        976,
        977,
        978,
        979,
        980,
        981,
        982,
        983,
        985,
        986,
        987,
        988,
        989,
        990,
        991,
        992,
        993,
        995,
        996,
        997,
        998,
        999,
        1000,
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
