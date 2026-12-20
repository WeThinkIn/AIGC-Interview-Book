"""Check CN examples and independent oracles for 801 to 900."""

import sys, unittest, random, math, re, string
from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations, product, groupby, chain
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode, ListNode, linked, collect
from test_lcr_a import random_bst
from test_core import serialize

BATCH = Batch("ninth", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from operator import or_, xor
from functools import reduce


def post(p):
    return post(p.left) + post(p.right) + [p.val] if p else []


def paths(edges, start):
    dist = {start: 0}
    q = [start]
    for u in q:
        for v in edges[u]:
            if v not in dist:
                dist[v] = 1 + dist[u]
                q.append(v)
    return dist


def make_graph(n, edges):
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def largest(board):
    cells = {(i, j) for i, row in enumerate(board) for j, v in enumerate(row) if v}
    n = len(board)
    best = len(cells) if len(cells) == n * n else 0
    for extra in set(product(range(n), repeat=2)) - cells:
        todo = [extra]
        seen = {extra}
        for i, j in todo:
            for x, y in DIRS:
                p = (i + x, j + y)
                if p in cells and p not in seen:
                    seen.add(p)
                    todo.append(p)
        best = max(best, len(seen))
    return best


def coords(s):
    from decimal import Decimal

    def forms(a):
        for i in range(1, len(a) + 1):
            fmt = a[:i] + ("." if i < len(a) else "") + a[i:]
            num = format(Decimal(fmt), "f")
            if "." in num:
                num = num.rstrip("0").rstrip(".")
            if fmt == num:
                yield fmt

    return sorted(
        f"({a}, {b})"
        for i in range(1, len(s))
        for a in forms(s[:i])
        for b in forms(s[i:])
    )


@lru_cache(None)
def twosoup(a, b):
    if a <= 0:
        return 0.5 if b <= 0 else 1.0
    if b <= 0:
        return 0.0
    return sum(twosoup(a - t, b - 100 + t) for t in [100, 75, 50, 25]) / 4


@lru_cache(None)
def wins(nums):
    if not reduce(xor, nums, 0):
        return True
    return any(not wins(nums[:i] + nums[i + 1 :]) for i in range(len(nums)))


def bfs_car(goal):
    states = [(0, 1)]
    seen = set(states)
    steps = 0
    while states:
        nxt = []
        for pos, speed in states:
            if pos == goal:
                return steps
            for new in ((pos + speed, 2 * speed), (pos, 1 if speed < 0 else -1)):
                if new not in seen and abs(new[0]) <= 3 * goal + 1:
                    seen.add(new)
                    nxt.append(new)
        states = nxt
        steps += 1


def contiguous(s):
    for i in range(len(s)):
        for j in range(i + 1, len(s) + 1):
            yield s[i:j]


def ranges(n):
    return range(n)


def first_different(s1, s2):
    seen = {s1}
    q = [(s1, 0)]
    for s, d in q:
        if s == s2:
            return d
        for i, j in combinations(range(len(s)), 2):
            b = list(s)
            b[i], b[j] = b[j], b[i]
            z = "".join(b)
            if z not in seen:
                seen.add(z)
                q.append((z, d + 1))


def room_model(used, m):
    return max(
        (x for x in range(m) if x not in used),
        key=lambda x: min([m] + [abs(x - y) for y in used]),
    )


def obj(t, n, fn, ops, vals):
    item = fn(*vals[0])
    used = set()
    data = []
    if n == 900:
        xs = vals[0][0]
        data = [v for k, v in zip(xs[::2], xs[1::2]) for _ in range(k)]
    result = [None]
    for op, row in zip(ops[1:], vals[1:], strict=True):
        want = None
        if n == 855:
            if op == "seat":
                want = room_model(used, vals[0][0])
                used.add(want)
            else:
                used.remove(row[0])
        elif n == 895:
            if op == "push":
                data.append(row[0])
            else:
                counter = Counter(data)
                best = max(counter.values())
                i = max(i for i, x in enumerate(data) if counter[x] == best)
                want = data.pop(i)
        elif n == 900:
            want = data[row[0] - 1] if len(data) >= row[0] else -1
            data = data[row[0] :]
        got = getattr(item, op)(*row)
        t.assertEqual(got, want, (n, op, row))
        result.append(got)
    return result


def all_rooms(a):
    walls = {}
    origin = None
    goals = set()
    for i, row in enumerate(a):
        for j, c in enumerate(row):
            if c == "@":
                origin = i, j
            if c.islower():
                goals.add(c)
            if c != "#":
                walls[i, j] = c
    q = [(origin, frozenset(), 0)]
    seen = set()
    for p, keys, d in q:
        if keys == goals:
            return d
        if (p, keys) in seen:
            continue
        seen.add((p, keys))
        i, j = p
        for u, v in DIRS:
            cell = i + u, j + v
            if cell not in walls:
                continue
            c = walls[cell]
            if c.isupper() and c.lower() not in keys:
                continue
            q.append((cell, keys | {c} if c.islower() else keys, d + 1))
    return -1


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (855, 895, 900):
        got = want = obj(t, n, fn, *args)
    elif n == 817:
        head, refs = linked(a)
        want = sum(1 for v, _ in groupby(x in args[1] for x in a) if v)
        got = fn(head, args[1])
        t.assertEqual(collect(head), refs)
    elif n == 865:
        root = tree(a)
        chains = []

        def visit(p, path):
            if not p:
                chains.append(path)
                return
            visit(p.left, path + [p])
            visit(p.right, path + [p])

        visit(root, [])
        h = max(map(len, chains))
        ancestor = next(
            row[0]
            for row in reversed(list(zip(*(s for s in chains if len(s) == h))))
            if len(set(row)) == 1
        )
        result = fn(root)
        t.assertIs(result, ancestor)
        want = got = serialize(result)
    elif n == 872:
        leaves = lambda p: [x.val for x in nodes(p) if not x.left and not x.right]
        x, y = map(tree, args)
        want = leaves(x) == leaves(y)
        got = fn(x, y)
    elif n == 876:
        head, refs = linked(a)
        selected = fn(head)
        t.assertIs(selected, refs[len(refs) // 2])
        got = [x.val for x in collect(selected)]
        want = a[len(a) // 2 :]
    elif n == 889:
        p = fn(*args)
        t.assertEqual([v.val for v in nodes(p)], a)
        t.assertEqual(post(p), args[1])
        return
    else:
        got = fn(*deepcopy(args))
        if n == 801:

            def possible(s):
                left, right = zip(
                    *[
                        (b, x) if i in s else (x, b)
                        for i, (x, b) in enumerate(zip(*args))
                    ]
                )
                return all(x < y for r in (left, right) for x, y in zip(r, r[1:]))

            want = next(len(s) for s in subsets(range(len(a))) if possible(s))
        elif n == 802:

            def safe(u, path):
                return u not in path and all(safe(v, path | {u}) for v in a[u])

            want = [x for x in range(len(a)) if safe(x, set())]
        elif n == 804:
            codes = dict(
                zip(
                    string.ascii_lowercase,
                    ".-|-...|-.-.|-..|.|..-.|--.|....|..|.---|-.-|.-..|--|-.|---|.--.|--.-|.-.|...|-|..-|...-|.--|-..-|-.--|--..".split(
                        "|"
                    ),
                )
            )
            want = len({"".join(codes[c] for c in w) for w in a})
        elif n == 805:
            want = any(
                len(xs) * sum(a) == sum(xs) * len(a)
                for xs in subsets(a)
                if 0 < len(xs) < len(a)
            )
        elif n == 806:
            lines = [0]
            for c in args[1]:
                x = a[ord(c) - 97]
                if lines[-1] + x > 100:
                    lines.append(0)
                lines[-1] += x
            want = [len(lines), lines[-1]]
        elif n == 807:
            want = sum(
                min(max(row), max(col[j] for col in a)) - x
                for row in a
                for j, x in enumerate(row)
            )
        elif n == 808:
            want = twosoup(a, a)
        elif n == 809:

            def options(w):
                parts = [""]
                for c, g in groupby(w):
                    l = len(list(g))
                    parts = [
                        x + c * k
                        for x in parts
                        for k in (range(1, l + 1) if l >= 3 else [l])
                    ]
                return set(parts)

            valid = options(a)
            want = sum(w in valid for w in args[1])
        elif n == 810:
            want = wins(tuple(a))
        elif n == 812:
            want = max(
                abs(x * (v - q) + u * (q - y) + p * (y - v)) / 2
                for (x, y), (u, v), (p, q) in combinations(a, 3)
            )
        elif n == 813:

            def avg(cuts):
                endpoints = (0,) + cuts + (len(a),)
                return sum(
                    sum(a[i:j]) / (j - i) for i, j in zip(endpoints, endpoints[1:])
                )

            want = max(avg(c) for c in subsets(range(1, len(a))) if len(c) < args[1])
        elif n == 815:
            _, src, dst = args
            todo = [(i, 1) for i, line in enumerate(a) if src in line]
            seen = {i for i, d in todo}
            want = 0 if src == dst else -1
            if src != dst:
                for i, d in todo:
                    if dst in a[i]:
                        want = d
                        break
                    for j, b in enumerate(a):
                        if j not in seen and set(b) & set(a[i]):
                            todo.append((j, d + 1))
                            seen.add(j)
        elif n == 816:
            want = coords(a[1:-1])
        elif n == 818:
            want = bfs_car(a)
        elif n == 819:
            word = a.lower()
            for c in string.punctuation:
                word = word.replace(c, " ")
            allowed = [x for x in word.split() if x not in args[1]]
            want = max(allowed, key=allowed.count)
        elif n == 821:
            want = [
                min(abs(i - j) for j, x in enumerate(a) if x == args[1])
                for i in range(len(a))
            ]
        elif n == 822:

            def options(bits):
                front = {args[b][i] for i, b in enumerate(bits)}
                return {args[1 - b][i] for i, b in enumerate(bits)} - front

            want = min(
                set().union(*(options(b) for b in product((0, 1), repeat=len(a)))),
                default=0,
            )
        elif n == 823:

            @lru_cache(None)
            def trees(x):
                return 1 + sum(trees(i) * trees(j) for i in a for j in a if i * j == x)

            want = sum(trees(x) for x in a) % 1000000007
        elif n == 824:
            want = " ".join(
                (w if w[0].lower() in "aeiou" else w[1:] + w[:1]) + "ma" + "a" * i
                for i, w in enumerate(a.split(), 1)
            )
        elif n == 825:
            want = sum(
                not (y <= 0.5 * x + 7 or y > x or y > 100 and x < 100)
                for x, y in permutations(a, 2)
            )
        elif n == 826:
            want = sum(
                max([0] + [p for d, p in zip(a, args[1]) if d <= w]) for w in args[2]
            )
        elif n == 827:
            want = largest(a)
        elif n == 828:
            want = sum(sum(v == 1 for v in Counter(s).values()) for s in contiguous(a))
        elif n == 829:
            want = sum(
                2 * a % k == 0 and (2 * a // k - k + 1) % 2 == 0 and 2 * a // k >= k + 1
                for k in range(1, a + 1)
            )
        elif n == 830:
            want = [[m.start(), m.end() - 1] for m in re.finditer(r"(.)\1{2,}", a)]
        elif n == 831:
            if "@" in a:
                pos = a.index("@")
                want = (a[0] + "*****" + a[pos - 1 :]).lower()
            else:
                num = re.sub("[^0-9]", "", a)
                want = (
                    ["", "+*-", "+**-", "+***-"][len(num) - 10] + "***-***-" + num[-4:]
                )
        elif n == 832:
            want = [list(map(lambda x: x ^ 1, row))[::-1] for row in a]
        elif n == 833:
            want = a
            for i, src, dst in sorted(zip(*args[1:]), reverse=True):
                if a[i : i + len(src)] == src:
                    want = want[:i] + dst + want[i + len(src) :]
        elif n == 834:
            g = make_graph(a, args[1])
            want = [sum(paths(g, u).values()) for u in range(a)]
        elif n == 835:
            first, second = [
                [(i, j) for i, row in enumerate(b) for j, x in enumerate(row) if x]
                for b in args
            ]
            want = max(
                Counter((i - u, j - v) for i, j in first for u, v in second).values(),
                default=0,
            )
        elif n == 836:
            x, y, u, v = a
            p, q, r, s = args[1]
            want = not (u <= p or r <= x or v <= q or s <= y)
        elif n == 837:
            _, k, pts = args

            @lru_cache(None)
            def odds(i):
                if i >= k:
                    return float(i <= a)
                return sum(odds(j) for j in range(i + 1, i + pts + 1)) / pts

            want = odds(0)
        elif n == 838:
            want = a
            while True:
                temp = list(want)
                for i, c in enumerate(want):
                    if c == ".":
                        left = i > 0 and want[i - 1] == "R"
                        right = i + 1 < len(a) and want[i + 1] == "L"
                        if left != right:
                            temp[i] = "R" if left else "L"
                if want == "".join(temp):
                    break
                want = "".join(temp)

        elif n == 840:

            def magic(i, j):
                b = [row[j : j + 3] for row in a[i : i + 3]]
                return sorted(chain(*b)) == list(range(1, 10)) and all(
                    sum(row) == 15
                    for row in b
                    + list(zip(*b))
                    + [[b[i][i] for i in range(3)], [b[i][2 - i] for i in range(3)]]
                )

            want = sum(
                magic(i, j) for i in range(len(a) - 2) for j in range(len(a[0]) - 2)
            )
        elif n == 841:
            want = len(paths(a, 0)) == len(a)
        elif n == 842:

            def valid(i, arr):
                if i == len(a):
                    return len(arr) >= 3
                for j in range(i + 1, min(i + 11, len(a) + 1)):
                    if j > i + 1 and a[i] == "0":
                        break
                    v = int(a[i:j])
                    if v > 2147483647:
                        break
                    if len(arr) >= 2 and v != arr[-1] + arr[-2]:
                        continue
                    if valid(j, arr + [v]):
                        return True
                return False

            t.assertEqual(bool(got), valid(0, []))
            if expected is not None:
                t.assertEqual(bool(got), bool(expected))
            if got:
                t.assertGreaterEqual(len(got), 3)
                t.assertEqual("".join(map(str, got)), a)
                t.assertTrue(all(type(x) is int and 0 <= x < 2**31 for x in got))
                t.assertTrue(all(x + y == z for x, y, z in zip(got, got[1:], got[2:])))
            return
        elif n == 844:

            def reduce_string(s):
                while "#" in s:
                    i = s.index("#")
                    s = s[: max(0, i - 1)] + s[i + 1 :]
                return s

            want = reduce_string(a) == reduce_string(args[1])
        elif n == 845:

            def mountain(b):
                peak = b.index(max(b))
                return 0 < peak < len(b) - 1 and all(
                    x < y if i < peak else x > y
                    for i, (x, y) in enumerate(zip(b, b[1:]))
                )

            want = max((len(b) for b in contiguous(a) if mountain(b)), default=0)
        elif n == 846:
            k = args[1]

            @lru_cache(None)
            def ok(left):
                if not left:
                    return True
                for row in combinations(range(1, len(left)), k - 1):
                    used = (0,) + row
                    if all(left[j] == left[0] + i for i, j in enumerate(used)) and ok(
                        tuple(x for j, x in enumerate(left) if j not in used)
                    ):
                        return True
                return False

            want = ok(tuple(sorted(a)))
        elif n == 847:
            d = [paths(a, u) for u in range(len(a))]
            want = min(
                sum(d[i][j] for i, j in zip(seq, seq[1:]))
                for seq in permutations(range(len(a)))
            )
        elif n == 848:
            b = [ord(c) - 97 for c in a]
            for i, k in enumerate(args[1]):
                for j in range(i + 1):
                    b[j] += k
            want = "".join(chr(x % 26 + 97) for x in b)
        elif n == 849:
            want = max(
                min(abs(i - j) for j, v in enumerate(a) if v)
                for i, x in enumerate(a)
                if not x
            )
        elif n == 850:
            xs = sorted({x for row in a for x in row[::2]})
            ys = sorted({y for row in a for y in row[1::2]})
            want = (
                sum(
                    (u - x) * (v - y)
                    for x, u in zip(xs, xs[1:])
                    for y, v in zip(ys, ys[1:])
                    if any(l <= x < u <= r and b <= y < v <= h for l, b, r, h in a)
                )
                % 1000000007
            )
        elif n == 851:
            quiet = args[1]
            above = [set() for x in quiet]
            for rich, poor in a:
                above[poor].add(rich)
            want = [
                min(paths(above, i), key=quiet.__getitem__) for i in range(len(quiet))
            ]
        elif n == 853:
            arrivals = [Fraction(a - p, v) for p, v in sorted(zip(args[1], args[2]))]
            want = sum(
                x > max(arrivals[i + 1 :], default=0) for i, x in enumerate(arrivals)
            )
        elif n == 854:
            want = first_different(*args)
        elif n == 856:

            def score(s):
                if not s:
                    return 0
                d = 0
                for i, c in enumerate(s):
                    d += 1 if c == "(" else -1
                    if d == 0:
                        return (1 if i == 1 else 2 * score(s[1:i])) + score(s[i + 1 :])

            want = score(a)
        elif n == 857:
            _, wage, k = args
            want = float(
                min(
                    sum(a[i] for i in p) * max(Fraction(wage[i], a[i]) for i in p)
                    for p in combinations(range(len(a)), k)
                )
            )
        elif n == 858:
            p, q = args
            x, y = 1, q
            while y % p:
                x += 1
                y += q
            want = 2 if x % 2 == 0 else y // p % 2
        elif n == 859:
            want = any(
                a[:i] + a[j] + a[i + 1 : j] + a[i] + a[j + 1 :] == args[1]
                for i, j in combinations(range(len(a)), 2)
            )
        elif n == 860:
            money = {(0, 0)}
            for bill in a:
                money = {
                    (f - i + int(bill == 5), g - j + int(bill == 10))
                    for f, g in money
                    for i in range(min(f, 3) + 1)
                    for j in range(min(g, 1) + 1)
                    if 5 * i + 10 * j == bill - 5
                }
            want = bool(money)
        elif n == 861:

            def value(r, c):
                return sum(
                    sum((v ^ (i in r) ^ (j in c)) << j for j, v in enumerate(row[::-1]))
                    for i, row in enumerate(a)
                )

            want = max(
                value(r, c)
                for r in subsets(range(len(a)))
                for c in subsets(range(len(a[0])))
            )
        elif n == 862:
            want = min((len(b) for b in contiguous(a) if sum(b) >= args[1]), default=-1)
        elif n == 864:
            want = all_rooms(a)
        elif n == 866:
            want = max(a, 2)
            while str(want) != str(want)[::-1] or any(
                want % z == 0 for z in range(2, math.isqrt(want) + 1)
            ):
                want += 1
        elif n == 867:
            want = [list(row) for row in zip(*a)]
        elif n == 868:
            bits = [i for i, v in enumerate(bin(a)) if v == "1"]
            want = max((j - i for i, j in zip(bits, bits[1:])), default=0)
        elif n == 869:
            want = any(Counter(str(2**i)) == Counter(str(a)) for i in range(34))
        elif n == 870:
            t.assertCountEqual(got, a)

            def advantage(seq):
                return sum(x > v for x, v in zip(seq, args[1]))

            t.assertEqual(advantage(got), max(map(advantage, permutations(a))))
            if expected is not None:
                t.assertEqual(advantage(got), advantage(expected))
            return
        elif n == 871:

            def reach(seq):
                fuel = args[1]
                for pos, f in seq:
                    if pos > fuel:
                        return False
                    fuel += f
                return fuel >= a

            want = next((len(seq) for seq in subsets(args[2]) if reach(seq)), -1)
        elif n == 877:

            @lru_cache(None)
            def diff(xs):
                return max(xs[0] - diff(xs[1:]), xs[-1] - diff(xs[:-1])) if xs else 0

            want = diff(tuple(a)) > 0
        elif n == 878:
            _, x, y = args
            want = (
                sorted(set(range(x, x * a + 1, x)) | set(range(y, y * a + 1, y)))[a - 1]
                % 1000000007
            )
        elif n == 879:
            _, goal, size, profit = args
            want = (
                sum(
                    sum(size[i] for i in sub) <= a
                    and sum(profit[i] for i in sub) >= goal
                    for sub in subsets(range(len(size)))
                )
                % 1000000007
            )
        elif n == 880:
            k = args[1]
            s = ""
            for c in a:
                s = s * int(c) if c.isdigit() else s + c
                if len(s) >= k:
                    break
            want = s[k - 1]
        elif n == 881:
            limit = args[1]

            @lru_cache(None)
            def boats(seq):
                if not seq:
                    return 0
                return 1 + min(
                    [boats(seq[1:])]
                    + [
                        boats(seq[1:i] + seq[i + 1 :])
                        for i in range(1, len(seq))
                        if seq[0] + seq[i] <= limit
                    ]
                )

            want = boats(tuple(a))
        elif n == 882:
            idx = args[2]
            edges = []
            for x, y, cnt in a:
                line = [x] + list(range(idx, idx + cnt)) + [y]
                idx += cnt
                edges.extend(zip(line, line[1:]))
            want = sum(d <= args[1] for d in paths(make_graph(idx, edges), 0).values())
        elif n in (883, 892):
            cubes = {
                (i, j, h)
                for i, row in enumerate(a)
                for j, x in enumerate(row)
                for h in range(x)
            }
            if n == 883:
                want = sum(
                    len({(p[i], p[j]) for p in cubes})
                    for i, j in combinations(range(3), 2)
                )
            else:
                want = sum(
                    (i + x, j + y, h + z) not in cubes
                    for i, j, h in cubes
                    for x, y, z in [
                        (1, 0, 0),
                        (-1, 0, 0),
                        (0, 1, 0),
                        (0, -1, 0),
                        (0, 0, 1),
                        (0, 0, -1),
                    ]
                )
        elif n == 884:
            words = " ".join(args).split()
            want = sorted(w for w in words if words.count(w) == 1)
        elif n == 885:
            rows, cols, x, y = args

            def order(p):
                i, j = p[0] - x, p[1] - y
                radius = max(abs(i), abs(j))
                if j == radius and i > -radius:
                    return (radius, 0, i)
                if i == radius:
                    return (radius, 1, -j)
                if j == -radius:
                    return (radius, 2, -i)
                return (radius, 3, j)

            want = sorted(([r, c] for r in range(rows) for c in range(cols)), key=order)
        elif n == 886:
            want = any(
                all((x in p) != (y in p) for x, y in args[1])
                for p in subsets(range(1, a + 1))
            )
        elif n == 887:

            @lru_cache(None)
            def drops(k, h):
                if k == 1 or h <= 1:
                    return h
                return 1 + min(
                    max(drops(k - 1, i - 1), drops(k, h - i)) for i in range(1, h + 1)
                )

            want = drops(*args)
        elif n == 888:
            x, y = got
            t.assertIn(x, a)
            t.assertIn(y, args[1])
            t.assertEqual(sum(a) - x + y, sum(args[1]) - y + x)
            return
        elif n == 890:
            p = args[1]
            want = sorted(
                w
                for w in a
                if all(
                    (w[i] == w[j]) == (p[i] == p[j])
                    for i, j in combinations(range(len(p)), 2)
                )
            )
        elif n == 891:
            want = sum(max(x) - min(x) for x in subsets(a) if x) % 1000000007
        elif n == 893:
            reps = []
            for w in a:
                if not any(
                    Counter(w[::2]) == Counter(u[::2])
                    and Counter(w[1::2]) == Counter(u[1::2])
                    for u in reps
                ):
                    reps.append(w)
            want = len(reps)
        elif n == 896:
            want = a == sorted(a) or a == sorted(a, reverse=True)
        elif n == 898:
            want = len({reduce(or_, b) for b in contiguous(a)})
        elif n == 899:
            seen = {a}
            q = [a]
            for s in q:
                for i in range(args[1]):
                    nxt = s[:i] + s[i + 1 :] + s[i]
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
            want = min(seen)
        else:
            raise AssertionError(n)
    if n in (816, 884, 890):
        got = sorted(got)
        if expected is not None:
            expected = sorted(expected)
    if n in (808, 812, 813, 837, 857):
        t.assertAlmostEqual(got, want, delta=1e-5)
        if expected is not None:
            t.assertAlmostEqual(got, expected, delta=1e-5)
    else:
        t.assertEqual(got, want, args)
        if expected is not None:
            t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def word(k, alphabet="abc"):
        return "".join(r.choices(alphabet, k=k))

    def arr(m, lo, hi):
        return [ri(lo, hi) for _ in range(m)]

    def board(m, h, D=1):
        return [arr(h, 0, D) for _ in range(m)]

    def rect(lo, hi):
        x, u = sorted(r.sample(range(lo, hi), 2))
        y, v = sorted(r.sample(range(lo, hi), 2))
        return [x, y, u, v]

    if n == 808:
        for x in [0, 1, 24, 25, 26, 49, 51, 74, 75, 76, 199, 500, 2025, 5000, 6011]:
            yield [x]
    elif n == 818:
        for x in range(1, 121):
            yield [x]
    elif n == 829:
        for x in range(1, 401):
            yield [x]
    elif n == 842:
        for s in [
            "0000",
            "0123",
            "01123581321",
            "214748364702147483647",
            "214748364712147483648",
            "123456579",
            "1111111111111",
            "11235813",
        ]:
            yield [s]
    elif n == 866:
        for x in [
            1,
            2,
            3,
            4,
            5,
            7,
            9,
            11,
            12,
            100,
            101,
            102,
            999,
            1001,
            9989,
            10001,
            10333,
        ]:
            yield [x]
    elif n == 865:
        yield [[0, None, 1, None, 2, None, 3]]
    elif n == 899:
        for i in range(1, 7):
            for letters in product("ab", repeat=i):
                yield ["".join(letters), 1]
    for trial in range(80):
        m = ri(1, 9)
        if n == 801:
            k = m + 1
            a, b = [sorted(r.sample(range(25), k)) for _ in range(2)]
            for i in range(k):
                if ri(0, 1):
                    a[i], b[i] = b[i], a[i]
            yield [a, b]
        elif n in (802, 841):
            k = m + 1
            yield [[sorted(i for i in range(k) if ri(0, 4) == 0) for _ in range(k)]]
        elif n == 804:
            yield [[word(ri(1, 12), string.ascii_lowercase) for _ in range(m)]]
        elif n == 805:
            yield [arr(ri(1, 11), 0, 20)]
        elif n == 806:
            yield [arr(26, 2, 10), word(ri(1, 100), string.ascii_lowercase)]
        elif n == 807:
            yield [board(m, m, 100)]
        elif n == 808:
            yield [ri(0, 300)]
        elif n == 809:
            s = word(m, "ab")
            yield [
                "".join(c * ri(1, 4) for c in s),
                [s] + [word(ri(1, 12), "ab") for _ in range(7)],
            ]
        elif n == 810:
            yield [arr(ri(1, 7), 0, 7)]
        elif n == 812:
            yield [
                [
                    list(p)
                    for p in r.sample(list(product(range(-4, 5), repeat=2)), m + 2)
                ]
            ]
        elif n == 813:
            yield [arr(m, 1, 15), ri(1, m)]
        elif n == 815:
            yield [
                [r.sample(range(12), ri(1, 5)) for _ in range(m)],
                ri(0, 12),
                ri(0, 12),
            ]
        elif n == 816:
            yield ["(" + word(m + 1, "00001234") + ")"]
        elif n == 817:
            a = r.sample(range(m), m)
            yield [a, r.sample(a, ri(1, m))]
        elif n == 818:
            yield [ri(121, 350)]
        elif n == 819:
            t = word(m)
            other = t + "t"
            a = [t, t.upper(), other, "stop", "sTop", "STOP", other + "e"]
            r.shuffle(a)
            yield [r.choice(["! ", "?", "' ", ", ", "; ", ". "]).join(a), ["stop"]]
        elif n == 821:
            s = word(m * 2)
            yield [s, r.choice(s)]
        elif n == 822:
            yield [arr(m, 1, 8), arr(m, 1, 8)]
        elif n == 823:
            yield [
                r.sample(
                    [
                        2,
                        3,
                        4,
                        5,
                        6,
                        8,
                        9,
                        10,
                        12,
                        15,
                        16,
                        18,
                        20,
                        24,
                        27,
                        30,
                        32,
                        36,
                        48,
                        54,
                        64,
                        81,
                        96,
                    ],
                    m,
                )
            ]
        elif n == 824:
            yield [" ".join(word(ri(1, 8), string.ascii_letters) for i in range(m))]
        elif n == 825:
            yield [arr(ri(1, 30), 1, 120)]
        elif n == 826:
            yield [arr(m, 1, 30), arr(m, 1, 30), arr(ri(1, 13), 1, 30)]
        elif n in (827, 832, 835):
            k = ri(1, 6)
            yield [board(k, k) for _ in range(2 if n == 835 else 1)]
        elif n == 828:
            yield [word(m * 2, "ABCDE")]
        elif n == 829:
            yield [ri(401, 3000)]
        elif n == 830:
            yield [word(m * 4, "aab")]
        elif n == 831:
            if trial % 2:
                yield [word(m + 1, string.ascii_letters) + "@Example.org"]
            else:
                yield [
                    "+"
                    + word(ri(0, 3), "234")
                    + " ("
                    + word(3, "125")
                    + ") "
                    + word(3, "780")
                    + "-"
                    + word(4, "5603")
                ]
        elif n == 833:
            s = word(m * 3)
            pairs = [
                (i, s[i : i + ri(1, 3)] if ri(0, 1) else "z", word(ri(1, 5)))
                for i in range(0, len(s), 3)
            ]
            r.shuffle(pairs)
            yield [s, *map(list, zip(*pairs))]
        elif n == 834:
            k = ri(1, 18)
            yield [k, [[i, r.randrange(i)] for i in range(1, k)]]
        elif n == 836:
            yield [rect(-10, 11), rect(-10, 11)]
        elif n == 837:
            k = ri(0, 25)
            yield [k + ri(0, 16), k, ri(1, 16)]
        elif n == 838:
            yield [word(m * 4, "....LR")]
        elif n == 840:
            if trial % 3 == 0:
                a = [[8, 1, 6], [3, 5, 7], [4, 9, 2]]
                if trial % 2:
                    a = a[::-1]
                if trial % 4:
                    a[r.randrange(3)][r.randrange(3)] = ri(0, 15)
                yield [a]
            else:
                yield [board(m, ri(1, 9), 15)]
        elif n == 842:
            if trial % 2:
                p = [ri(0, 999), ri(0, 999)]
                for _ in range(m):
                    p.append(sum(p[-2:]))
                yield ["".join(map(str, p))]
            else:
                yield [word(m * 2, "0011223456789")]
        elif n == 844:
            yield [word(m, "ab##"), word(ri(1, 9), "ab##")]
        elif n == 845:
            yield [arr(m * 2, 0, 10)]
        elif n == 846:
            yield [arr(m, 0, 6), ri(1, m)]
        elif n == 847:
            k = ri(1, 6)
            edges = [[i, r.randrange(i)] for i in range(1, k)] + [
                (x, y) for x, y in combinations(range(k), 2) if ri(0, 4) == 0
            ]
            yield [[sorted(row) for row in make_graph(k, edges)]]
        elif n == 848:
            yield [word(m, string.ascii_lowercase), arr(m, 0, 10**9)]
        elif n == 849:
            a = [0, 1] + arr(m, 0, 1)
            r.shuffle(a)
            yield [a]
        elif n == 850:
            yield [[rect(0, 10) for _ in range(m)]]
        elif n == 851:
            order = r.sample(range(m), m)
            yield [
                [[x, y] for x, y in combinations(order, 2) if ri(0, 3) == 0],
                r.sample(range(m), m),
            ]
        elif n == 853:
            t = ri(m, 50)
            yield [t, r.sample(range(t), m), arr(m, 1, 10)]
        elif n == 854:
            s = word(ri(1, 7), "abc")
            yield [s, "".join(r.sample(s, len(s)))]
        elif n == 855:
            ops = ["ExamRoom"]
            data = [[m]]
            used = set()
            for _ in range(65):
                if not used or len(used) < m and ri(0, 2):
                    ops.append("seat")
                    data.append([])
                    used.add(room_model(used, m))
                else:
                    x = r.choice(sorted(used))
                    used.remove(x)
                    ops.append("leave")
                    data.append([x])
            yield [ops, data]
        elif n == 856:
            s = ""
            for _ in range(m):
                i = ri(0, len(s))
                s = s[:i] + "()" + s[i:]
            yield [s]
        elif n == 857:
            yield [arr(m, 1, 30), arr(m, 1, 30), ri(1, m)]
        elif n == 858:
            p = ri(1, 75)
            yield [p, ri(0, p)]
        elif n == 859:
            x = list(word(m))
            y = x.copy()
            if ri(0, 1):
                r.shuffle(y)
            else:
                y = word(ri(1, 9))
            yield ["".join(x), "".join(y)]
        elif n == 860:
            yield [r.choices([5, 10, 20], weights=[5, 3, 2], k=ri(1, 40))]
        elif n == 861:
            yield [board(ri(1, 4), ri(1, 5))]
        elif n == 862:
            yield [arr(m * 2, -20, 20), ri(1, 60)]
        elif n == 864:
            width = ri(3, 6)
            k = ri(1, 3)
            a = list("@" + "abc"[:k] + "ABC"[:k]) + r.choices(
                "...#", k=width * 4 - 2 * k - 1
            )
            r.shuffle(a)
            yield [["".join(a[i : i + width]) for i in range(0, len(a), width)]]
        elif n == 865:
            yield [random_bst(r, m)]
        elif n == 866:
            yield [ri(1, 12000)]
        elif n == 867:
            yield [board(m, ri(1, 8), 50)]
        elif n == 868:
            yield [ri(1, 10**9)]
        elif n == 869:
            x = list(str(2 ** ri(0, 29)))
            r.shuffle(x)
            yield [int("".join(x)) if trial % 2 else ri(1, 10**9)]
        elif n == 870:
            k = ri(1, 7)
            yield [arr(k, 0, 20), arr(k, 0, 20)]
        elif n == 871:
            t = ri(m + 1, 80)
            yield [
                t,
                ri(1, t),
                [[x, ri(1, 25)] for x in sorted(r.sample(range(1, t), m))],
            ]
        elif n == 872:
            x = random_bst(r, m)
            yield [x, deepcopy(x) if trial % 3 == 0 else random_bst(r, m)]
        elif n == 876:
            yield [arr(m, 1, 100)]
        elif n == 877:
            a = arr(2 * m, 1, 50)
            if sum(a) % 2 == 0:
                a[-1] += 1
            yield [a]
        elif n == 878:
            yield [ri(1, 100), ri(2, 50), ri(2, 50)]
        elif n == 879:
            yield [ri(1, 15), ri(0, 20), arr(m, 1, 7), arr(m, 0, 12)]
        elif n == 880:
            s = word(1)
            size = 1
            for _ in range(ri(1, 10)):
                ch = word(1, "abc234")
                s += ch
                size = size * int(ch) if ch.isdigit() else size + 1
            yield [s, ri(1, min(500, size))]
        elif n == 881:
            k = ri(1, 20)
            yield [arr(m, 1, k), k]
        elif n == 882:
            yield [
                [
                    [i, j, ri(0, 5)]
                    for i, j in combinations(range(m), 2)
                    if ri(0, 3) == 0
                ],
                ri(0, 20),
                m,
            ]
        elif n in (883, 892):
            yield [board(m, m, 4)]
        elif n == 884:
            words = ["alpha", "beta", "gamma", "word", "plus"]
            yield [" ".join(r.choices(words, k=m)) for _ in range(2)]
        elif n == 885:
            cols = ri(1, 9)
            yield [m, cols, r.randrange(m), r.randrange(cols)]
        elif n == 886:
            yield [
                m,
                [[i, j] for i, j in combinations(range(1, m + 1), 2) if ri(0, 3) == 0],
            ]
        elif n == 887:
            yield [ri(1, 5), ri(1, 35)]
        elif n == 888:
            x, y = arr(2, 1, 30)
            a = arr(m, 1, 20)
            b = a.copy()
            a.extend([x, x])
            b.extend([y, y])
            r.shuffle(a)
            r.shuffle(b)
            yield [a, b]
        elif n == 889:
            p = tree(random_bst(r, m))
            for v, x in zip(nodes(p), r.sample(range(1, m + 1), m)):
                v.val = x
            yield [[v.val for v in nodes(p)], post(p)]
        elif n == 890:
            yield [[word(m) for _ in range(10)], word(m)]
        elif n == 891:
            yield [arr(m, 1, 100000)]
        elif n == 893:
            yield [[word(m, "ab") for _ in range(10)]]
        elif n == 895:
            ops = ["FreqStack"]
            data = [[]]
            size = 0
            for _ in range(50):
                if not size or ri(0, 2):
                    ops.append("push")
                    data.append([ri(0, 5)])
                    size += 1
                else:
                    ops.append("pop")
                    data.append([])
                    size -= 1
            yield [ops, data]
        elif n == 896:
            yield [arr(m, -5, 5)]
        elif n == 898:
            yield [arr(m * 2, 0, 255)]
        elif n == 899:
            s = word(ri(1, 7))
            yield [s, ri(1, len(s))]
        elif n == 900:
            data = [
                [list(chain.from_iterable((ri(0, 6), ri(0, 30)) for _ in range(m)))]
            ] + [[ri(1, 7)] for _ in range(15)]
            yield [["RLEIterator"] + ["next"] * 15, data]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        801,
        802,
        804,
        805,
        806,
        807,
        808,
        809,
        810,
        812,
        813,
        815,
        816,
        817,
        818,
        819,
        821,
        822,
        823,
        824,
        825,
        826,
        827,
        828,
        829,
        830,
        831,
        832,
        833,
        834,
        835,
        836,
        837,
        838,
        840,
        841,
        842,
        844,
        845,
        846,
        847,
        848,
        849,
        850,
        851,
        853,
        854,
        855,
        856,
        857,
        858,
        859,
        860,
        861,
        862,
        864,
        865,
        866,
        867,
        868,
        869,
        870,
        871,
        872,
        876,
        877,
        878,
        879,
        880,
        881,
        882,
        883,
        884,
        885,
        886,
        887,
        888,
        889,
        890,
        891,
        892,
        893,
        895,
        896,
        898,
        899,
        900,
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
