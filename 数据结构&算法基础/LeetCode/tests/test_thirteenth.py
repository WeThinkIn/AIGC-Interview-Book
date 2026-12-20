"""Check CN examples and independent oracles for 1201 to 1300."""

import sys, unittest, random, math, re, heapq, string
from collections import Counter
from copy import deepcopy
from itertools import combinations, product, chain
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch
from test_hot100 import ListNode, linked, collect

BATCH = Batch("thirteenth", dict(ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from test_tenth import blocks, segments


def design(t, n, fn, ops, values):
    obj = fn(*values[0])
    ans = [None]
    if n == 1206:
        bag = []
    else:
        all_values = ["".join(p) for p in combinations(*values[0])]
    for name, row in zip(ops[1:], values[1:], strict=True):
        got = getattr(obj, name)(*row)
        if n == 1206:
            value = row[0]
            want = value in bag
            if name == "add":
                bag.append(value)
                want = None
            if name == "erase" and want:
                bag.remove(value)
        elif name == "next":
            want = all_values.pop(0)
        else:
            want = bool(all_values)
        t.assertEqual(got, want, (name, row))
        ans.append(got)
    return ans


def snake(grid):
    cells = {(i, j) for i, row in enumerate(grid) for j, v in enumerate(row) if not v}
    pos = ((0, 0), (0, 1))
    seen = {pos}
    k = len(grid) - 1
    todo = [(pos, 0)]
    for pair, d in todo:
        if pair == ((k, k - 1), (k, k)):
            return d
        (i, j), (x, y) = pair
        options = [((i + u, j + v), (x + u, y + v)) for u, v in ((0, 1), (1, 0))]
        if all((i + u, j + v) in cells for u, v in product([0, 1], repeat=2)):
            options.append(((i, j), (i + 1, j) if i == x else (i, j + 1)))
        for new in options:
            if new not in seen and set(new) <= cells:
                seen.add(new)
                todo.append((new, d + 1))
    return -1


def sokoban(grid):
    symbols = {c: (i, j) for i, row in enumerate(grid) for j, c in enumerate(row)}
    cells = {
        (i, j) for i, row in enumerate(grid) for j, c in enumerate(row) if c != "#"
    }
    q = [(0, symbols["S"], symbols["B"])]
    done = set()
    while q:
        d, p, b = heapq.heappop(q)
        if b == symbols["T"]:
            return d
        if (p, b) in done:
            continue
        done.add((p, b))
        for x, y in DIRS:
            u, v = p[0] + x, p[1] + y
            new = (u + x, v + y) if (u, v) == b else b
            if (u, v) in cells and new in cells:
                heapq.heappush(q, (d + int(new != b), (u, v), new))
    return -1


def short(a, k):
    seen = {(0, 0, 0)}
    q = [(0, 0, 0, 0)]
    for i, j, cost, d in q:
        if (i, j) == (len(a) - 1, len(a[0]) - 1):
            return d
        for x, y in DIRS:
            u = i + x
            v = j + y
            if 0 <= u < len(a) and 0 <= v < len(a[0]):
                new = (u, v, cost + a[u][v])
                if new[-1] <= k and new not in seen:
                    seen.add(new)
                    q.append((*new, d + 1))
    return -1


def maxgold(a):
    qty = {(i, j): c for i, row in enumerate(a) for j, c in enumerate(row) if c}
    todo = [(p, {p}, v) for p, v in qty.items()]
    best = 0
    while todo:
        (x, y), used, total = todo.pop()
        best = max(best, total)
        for u, v in qty:
            if abs(u - x) + abs(v - y) == 1 and (u, v) not in used:
                todo.append(((u, v), used | {(u, v)}, total + qty[u, v]))
    return best


def aliases(s, edges):
    q = [s]
    seen = {s}
    for row in q:
        for x, y in edges:
            t = list(row)
            t[x], t[y] = t[y], t[x]
            name = "".join(t)
            if name not in seen:
                seen.add(name)
                q.append(name)
    return min(seen)


def swaps(a, b):
    k = len(a)
    seen = {a + b}
    q = [(a + b, 0)]
    for row, d in q:
        if row[:k] == row[k:]:
            return d
        for i, j in product(range(k), range(k, 2 * k)):
            if row[i] == row[j]:
                continue
            s = list(row)
            s[i], s[j] = s[j], s[i]
            x = "".join(s)
            if x not in seen:
                seen.add(x)
                q.append((x, d + 1))
    return -1


@lru_cache(None)
def tile(m, n):
    target = (1 << (m * n)) - 1

    @lru_cache(None)
    def count(board):
        if board == target:
            return 0
        k = next(i for i in range(m * n) if not (board >> i & 1))
        r, c = divmod(k, n)
        best = m * n
        for length in range(1, min(m - r, n - c) + 1):
            cells = sum(
                1 << (k + n * i + j) for i in range(length) for j in range(length)
            )
            if cells & board:
                break
            best = min(best, 1 + count(board | cells))
        return best

    return count(0)


def die(n, limits):
    @lru_cache(None)
    def ways(left, prev, k):
        if not left:
            return 1
        return sum(
            ways(left - 1, i, k + 1 if i == prev else 1)
            for i in range(6)
            if i != prev or k < limits[i]
        )

    return ways(n, -1, 0) % 1000000007


def removals(s):
    def valid(x):
        bal = 0
        for c in x:
            bal += (c == "(") - (c == ")")
            if bal < 0:
                return False
        return bal == 0

    pos = [i for i, c in enumerate(s) if c in "()"]
    matches = set()
    for count in range(len(pos) + 1):
        for drop in combinations(pos, count):
            x = "".join(c for i, c in enumerate(s) if i not in drop)
            if valid(x):
                matches.add(x)
        if matches:
            return matches


def winner(moves):
    b = [["."] * 3 for _ in range(3)]
    for i, (x, y) in enumerate(moves):
        b[x][y] = "AB"[i % 2]
    for row in (
        b
        + list(zip(*b))
        + [[b[i][i] for i in range(3)], [b[i][2 - i] for i in range(3)]]
    ):
        if len(set(row)) == 1 and row[0] != ".":
            return row[0]
    return "Draw" if len(moves) == 9 else "Pending"


def count_square(a, threshold):
    best = 0
    for i, row in enumerate(a):
        for j in range(len(row)):
            for d in range(1, min(len(a) - i, len(row) - j) + 1):
                total = sum(sum(xs[j : j + d]) for xs in a[i : i + d])
                if threshold is None:
                    best += total == d * d
                elif total <= threshold:
                    best = max(d, best)
    return best


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (1206, 1286):
        want = got = design(t, n, fn, *args)
    elif n == 1290:
        head, refs = linked(a)
        got = fn(head)
        t.assertEqual(collect(head), refs)
        want = int("".join(map(str, a)), 2)
    else:
        got = fn(*deepcopy(args))
        if n == 1201:
            want = sorted({v * i for v in args[1:] for i in range(1, a + 1)})[a - 1]
        elif n == 1202:
            want = aliases(*args)
        elif n == 1207:
            counts = [a.count(i) for i in set(a)]
            want = all(x != y for x, y in combinations(counts, 2))
        elif n == 1208:
            costs = [abs(ord(x) - ord(y)) for x, y in zip(a, args[1])]
            want = max(
                (len(s) for s in segments(costs) if sum(s) <= args[2]), default=0
            )
        elif n == 1209:
            pat = r"(.)\1{" + str(args[1] - 1) + "}"
            want = a
            while re.search(pat, want):
                want = re.sub(pat, "", want)
        elif n == 1210:
            want = snake(a)
        elif n == 1217:
            want = min(sum(abs(z - x) % 2 for x in a) for z in a)
        elif n == 1218:
            want = max(
                len(s)
                for s in subsets(a)
                if all(y - x == args[1] for x, y in zip(s, s[1:]))
            )
        elif n == 1219:
            want = maxgold(a)
        elif n == 1221:

            @lru_cache(None)
            def parts(s):
                return max(
                    [0]
                    + [
                        1 + parts(s[i:])
                        for i in range(2, len(s) + 1, 2)
                        if s[:i].count("L") == i // 2
                    ]
                )

            want = parts(a)
        elif n == 1222:
            u, v = args[1]
            want = []
            for x, y in a:
                if not (x == u or y == v or abs(x - u) == abs(y - v)):
                    continue
                d = max(abs(x - u), abs(y - v))
                if all(
                    [x + (u - x) * i // d, y + (v - y) * i // d] not in a
                    for i in range(1, d)
                ):
                    want.append([x, y])
        elif n == 1223:
            want = die(*args)
        elif n == 1224:
            want = max(
                k
                for k in range(1, len(a) + 1)
                if any(
                    len(set(Counter(a[:i] + a[i + 1 : k]).values())) <= 1
                    for i in range(k)
                )
            )
        elif n == 1227:

            @lru_cache(None)
            def prob(i, seats):
                if i == a - 1:
                    return float(i in seats)
                choices = seats if i == 0 or i not in seats else [i]
                return sum(
                    prob(i + 1, tuple(x for x in seats if x != v)) for v in choices
                ) / len(choices)

            want = prob(0, tuple(range(a)))
            t.assertAlmostEqual(got, want, delta=1e-6)
            if expected is not None:
                t.assertAlmostEqual(got, expected)
            return
        elif n == 1232:
            line = lambda p, q: (
                math.inf if p[0] == q[0] else Fraction(p[1] - q[1], p[0] - q[0])
            )
            want = len({line(p, q) for p, q in combinations(a, 2)}) == 1
        elif n == 1233:
            want = [
                x for x in a if not any(y != x and x.startswith(y + "/") for y in a)
            ]
        elif n == 1234:
            want = min(
                j - i
                for i in range(len(a) + 1)
                for j in range(i, len(a) + 1)
                if all(v <= len(a) // 4 for v in Counter(a[:i] + a[j:]).values())
            )
        elif n == 1235:

            def valid(group):
                return all(
                    args[1][i] <= a[j] or args[1][j] <= a[i]
                    for i, j in combinations(group, 2)
                )

            want = max(
                sum(args[2][i] for i in group)
                for group in subsets(range(len(a)))
                if valid(group)
            )
        elif n == 1238:
            t.assertEqual(got[0], args[1])
            t.assertCountEqual(got, range(1 << a))
            t.assertTrue(
                all(bin(x ^ y).count("1") == 1 for x, y in zip(got, got[1:] + got[:1]))
            )
            return
        elif n == 1239:
            want = max(
                len(s) for w in subsets(a) if len(s := "".join(w)) == len(set(s))
            )
        elif n == 1240:
            want = expected if public else tile(*args)
        elif n == 1247:
            want = swaps(*args)
        elif n == 1248:
            want = sum(sum(x % 2 for x in row) == args[1] for row in segments(a))
        elif n == 1249:
            valid = removals(a)
            t.assertIn(got, valid)
            if expected is not None:
                t.assertIn(expected, valid)
            return
        elif n == 1250:
            want = not any(all(x % i == 0 for x in a) for i in range(2, min(a) + 1))
        elif n == 1252:
            want = sum(
                sum((i == x) + (j == y) for x, y in args[2]) % 2
                for i, j in product(range(a), range(args[1]))
            )
        elif n == 1253:
            _, b, col = args
            possible = any(
                sum(row) == a
                and sum(v - x for v, x in zip(col, row)) == b
                and all(v - x in (0, 1) for v, x in zip(col, row))
                for row in product([0, 1], repeat=len(col))
            )
            t.assertEqual(bool(got), possible)
            if got:
                t.assertEqual(len(got), 2)
                t.assertTrue(
                    all(len(row) == len(col) and set(row) <= {0, 1} for row in got)
                )
                t.assertEqual(list(map(sum, got)), [a, b])
                t.assertEqual(list(map(sum, zip(*got))), col)
            return
        elif n == 1254:
            groups = blocks(
                (i, j) for i, row in enumerate(a) for j, v in enumerate(row) if v == 0
            )
            want = sum(
                all(0 < i < len(a) - 1 and 0 < j < len(a[0]) - 1 for i, j in row)
                for row in groups
            )
        elif n == 1255:
            chars = Counter(args[1])
            want = max(
                sum(args[2][ord(c) - 97] for c in chain(*w))
                for w in subsets(a)
                if not Counter(chain(*w)) - chars
            )
        elif n == 1260:
            w = len(a[0])
            data = list(chain(*a))
            for i in range(args[1]):
                data.insert(0, data.pop())
            want = [data[i : i + w] for i in range(0, len(data), w)]
        elif n == 1262:
            want = max(sum(b) for b in subsets(a) if not sum(b) % 3)
        elif n == 1263:
            want = sokoban(a)
        elif n == 1266:
            want = sum(
                abs(x - u) + abs(y - v) - min(abs(x - u), abs(y - v))
                for (x, y), (u, v) in zip(a, a[1:])
            )
        elif n == 1267:
            cells = [(i, j) for i, row in enumerate(a) for j, x in enumerate(row) if x]
            want = sum(
                any((x, y) != (u, v) and (x == u or y == v) for x, y in cells)
                for u, v in cells
            )
        elif n == 1268:
            want = [
                sorted(s for s in a if s.startswith(args[1][:i]))[:3]
                for i in range(1, len(args[1]) + 1)
            ]
        elif n == 1269:

            @lru_cache(None)
            def count(i, k):
                if not k:
                    return int(i == 0)
                return sum(
                    count(j, k - 1) for j in (i - 1, i, i + 1) if 0 <= j < args[1]
                )

            want = count(0, a) % 1000000007
        elif n == 1275:
            want = winner(a)
        elif n == 1276:
            want = next(
                (
                    [x, args[1] - x]
                    for x in range(args[1] + 1)
                    if x * 4 + (args[1] - x) * 2 == a
                ),
                [],
            )
        elif n == 1277:
            want = count_square(a, None)
        elif n == 1278:

            def changes(cuts):
                points = (0,) + cuts + (len(a),)
                return sum(
                    sum(x != y for x, y in zip(w, w[::-1])) // 2
                    for w in [a[i:j] for i, j in zip(points, points[1:])]
                )

            want = min(map(changes, combinations(range(1, len(a)), args[1] - 1)))
        elif n == 1281:
            b = list(map(int, str(a)))
            want = math.prod(b) - sum(b)
        elif n == 1283:
            want = next(
                k
                for k in range(1, max(a) + 1)
                if sum(math.ceil(x / k) for x in a) <= args[1]
            )
        elif n == 1284:
            cells = list(product(range(len(a)), range(len(a[0]))))

            def zero(seq):
                return all(
                    (v + sum(abs(i - x) + abs(j - y) <= 1 for x, y in seq)) % 2 == 0
                    for i, row in enumerate(a)
                    for j, v in enumerate(row)
                )

            want = next((len(row) for row in subsets(cells) if zero(row)), -1)
        elif n == 1287:
            want = next(x for x in a if a.count(x) > len(a) / 4)
        elif n == 1289:

            def best(i, prev):
                if i == len(a):
                    return 0
                return min(x + best(i + 1, j) for j, x in enumerate(a[i]) if j != prev)

            want = best(0, -1)
        elif n == 1291:
            want = [
                i
                for i in range(a, args[1] + 1)
                if all(int(x) + 1 == int(y) for x, y in zip(str(i), str(i)[1:]))
            ]
        elif n == 1292:
            want = count_square(*args)
        elif n == 1293:
            want = short(*args)
        elif n == 1295:
            want = sum(10 <= x < 100 or 1000 <= x < 10000 or x == 100000 for x in a)
        elif n == 1297:
            _, k, lo, hi = args
            freq = Counter(
                s for s in segments(a) if lo <= len(s) <= hi and len(set(s)) <= k
            )
            want = max(freq.values(), default=0)
        elif n == 1298:
            _, c, keys, inside, first = args
            boxes = set(first)
            opened = set()
            unlocked = {i for i, x in enumerate(a) if x}
            while boxes & unlocked - opened:
                batch = (boxes & unlocked) - opened
                opened.update(batch)
                for i in batch:
                    boxes.update(inside[i])
                    unlocked.update(keys[i])
            want = sum(c[i] for i in opened)
        elif n == 1299:
            want = [max(a[i + 1 :], default=-1) for i in range(len(a))]
        elif n == 1300:
            want = min(
                range(max(a) + 1),
                key=lambda k: abs(sum(min(x, k) for x in a) - args[1]),
            )
        else:
            raise AssertionError(n)
    if n in (1222, 1233):
        got = sorted(got)
        want = sorted(want)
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

    def board(m, k):
        return [arr(k, 0, 1) for _ in range(m)]

    if n == 1240:
        for i in range(1, 6):
            for j in range(i, 7):
                yield [i, j]
    if n == 1234:
        for c in ["QWER", "WWWW", "WERQWERQ", "QQQQQQQQ"]:
            yield [c]
    if n == 1224:
        for k in range(2, 7):
            for a in product(range(1, 4), repeat=k):
                yield [list(a)]
    if n == 1233:
        yield [["/ab", "/a", "/a/b", "/ab/zz", "/a/baa"]]
    if n == 1298:
        yield [[1, 0, 0], [1, 2, 3], [[1], [2], []], [[2], [], []], [0, 1]]
    for trial in range(68):
        m = ri(1, 8)
        if n == 1201:
            yield [ri(1, 100), ri(1, 20), ri(1, 20), ri(1, 20)]
        elif n == 1202:
            k = ri(1, 7)
            yield [word(k), [arr(2, 0, k - 1) for _ in range(m)]]
        elif n == 1206:
            ops = ["Skiplist"] + r.choices(["search", "erase", "add"], k=80)
            yield [ops, [[]] + [[ri(0, 10)] for _ in range(80)]]
        elif n == 1207:
            yield [arr(m * 3, -3, 3)]
        elif n == 1208:
            yield [word(m * 2), word(m * 2), ri(0, 15)]
        elif n == 1209:
            yield [word(m * 4, "aab"), ri(2, 5)]
        elif n == 1210:
            k = ri(2, 7)
            a = [r.choices((0, 1), weights=(4, 1), k=k) for _ in range(k)]
            a[0][0] = a[0][1] = a[-1][-1] = a[-1][-2] = 0
            yield [a]
        elif n == 1217:
            yield [arr(m, 1, 100)]
        elif n == 1218:
            yield [arr(m + 1, -6, 6), ri(-3, 3)]
        elif n == 1219:
            h, w = ri(1, 3), ri(1, 4)
            yield [[[ri(1, 30) if ri(0, 2) else 0 for _ in range(w)] for _ in range(h)]]
        elif n == 1221:
            vals = list("LR" * m)
            r.shuffle(vals)
            yield ["".join(vals)]
        elif n == 1222:
            x, *ps = r.sample(list(product(range(8), repeat=2)), ri(2, 64))
            yield [list(map(list, ps)), list(x)]
        elif n == 1223:
            yield [ri(1, 35), arr(6, 1, 15)]
        elif n == 1224:
            yield [arr(m * 2, 1, 5)]
        elif n == 1227:
            yield [ri(1, 8)]
        elif n == 1232:
            points = r.sample(list(product(range(-5, 5), repeat=2)), m + 1)
            yield [
                [list(p) for p in points]
                if trial % 3
                else [[x, 2 * x - 1] for x in range(m + 1)]
            ]
        elif n == 1233:
            yield [
                sorted(
                    {
                        "/" + "/".join(word(ri(1, 2)) for _ in range(ri(1, 4)))
                        for _ in range(10)
                    }
                )
            ]
        elif n == 1234:
            yield [word(m * 4, "QWER")]
        elif n == 1235:
            a = arr(m, 1, 30)
            yield [a, [x + ri(1, 12) for x in a], arr(m, 1, 40)]
        elif n == 1238:
            yield [m, ri(0, (1 << m) - 1)]
        elif n == 1239:
            yield [[word(ri(1, 4), "abcdefg") for _ in range(m)]]
        elif n == 1240:
            yield [ri(1, 5), ri(1, 5)]
        elif n == 1247:
            k = ri(1, 5)
            yield [word(k, "xy"), word(k, "xy")]
        elif n == 1248:
            yield [arr(m * 2, 1, 100), ri(1, 2 * m)]
        elif n == 1249:
            yield [word(m + 3, "abc()()")]
        elif n == 1250:
            yield [arr(m, 1, 100)]
        elif n == 1252:
            k = ri(1, 8)
            yield [m, k, [[r.randrange(m), r.randrange(k)] for _ in range(10)]]
        elif n == 1253:
            if trial % 2:
                a, b = board(2, m)
                yield [sum(a), sum(b), list(map(sum, zip(a, b)))]
            else:
                yield [ri(0, m), ri(0, m), arr(m, 0, 2)]
        elif n == 1254:
            yield [board(m, ri(1, 8))]
        elif n == 1255:
            yield [
                [word(ri(1, 5), "abcd") for _ in range(m)],
                list(word(ri(1, 15), "abcd")),
                arr(4, 0, 10) + [0] * 22,
            ]
        elif n == 1260:
            k = ri(1, 8)
            yield [[arr(k, -10, 10) for _ in range(m)], ri(0, 100)]
        elif n == 1262:
            yield [arr(m, 1, 100)]
        elif n == 1263:
            size = ri(3, 6)
            b = list("SBT" + word(size * size - 3, "....#"))
            r.shuffle(b)
            yield [[b[i : i + size] for i in range(0, len(b), size)]]
        elif n == 1266:
            yield [[arr(2, -100, 100) for _ in range(m)]]
        elif n == 1267:
            yield [board(m, ri(1, 10))]
        elif n == 1268:
            yield [sorted({word(ri(1, 8)) for _ in range(m * 3)}), word(ri(1, 6))]
        elif n == 1269:
            yield [ri(1, 24), ri(1, 10)]
        elif n == 1275:
            a = []
            for p in r.sample(list(product(range(3), repeat=2)), ri(1, 9)):
                a.append(list(p))
                if winner(a) != "Pending":
                    break
            yield [a]
        elif n == 1276:
            yield [ri(0, 80), ri(0, 30)]
        elif n == 1277:
            yield [board(m, ri(1, 7))]
        elif n == 1278:
            yield [word(m), ri(1, m)]
        elif n == 1281:
            yield [ri(1, 10**5)]
        elif n == 1283:
            yield [arr(m, 1, 90), ri(m, 5 * m)]
        elif n == 1284:
            yield [board(ri(1, 3), ri(1, 3))]
        elif n == 1286:
            s = "".join(sorted(r.sample(string.ascii_lowercase, m)))
            k = ri(1, m)
            ops = ["CombinationIterator"]
            for i in range(math.comb(m, k)):
                ops += ["hasNext", "hasNext", "next"]
            ops.append("hasNext")
            yield [ops, [[s, k]] + [[] for _ in ops[1:]]]
        elif n == 1287:
            k = ri(4, 60)
            c = ri(k // 4 + 1, k)
            yield [sorted([ri(1, 100)] * c + r.sample(range(101, 201), k - c))]
        elif n == 1289:
            k = ri(1, 5)
            yield [[arr(k, -9, 9) for _ in range(k)]]
        elif n == 1290:
            yield [arr(ri(1, 30), 0, 1)]
        elif n == 1291:
            k = ri(10, 10000)
            yield [k, k + ri(0, 600)]
        elif n == 1292:
            k = ri(1, 8)
            yield [[arr(k, 0, 10) for _ in range(m)], ri(0, 100)]
        elif n == 1293:
            k = ri(1, 8)
            a = board(m, k)
            a[0][0] = a[-1][-1] = 0
            yield [a, ri(1, m * k)]
        elif n == 1295:
            yield [arr(m, 1, 100000)]
        elif n == 1297:
            low, hi = sorted(arr(2, 1, 2 * m))
            yield [word(m * 2), ri(1, 3), low, hi]
        elif n == 1298:
            boxes = [[] for _ in range(m)]
            owned = [0]
            for i in range(1, m):
                if ri(0, 2):
                    boxes[r.randrange(i)].append(i)
                else:
                    owned.append(i)
            keys = [r.sample(range(m), ri(0, m)) for _ in range(m)]
            yield [arr(m, 0, 1), arr(m, 1, 500), keys, boxes, owned]
        elif n == 1299:
            yield [arr(m, 1, 1000)]
        elif n == 1300:
            yield [arr(m, 1, 100), ri(1, 1000)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1201,
        1202,
        1206,
        1207,
        1208,
        1209,
        1210,
        1217,
        1218,
        1219,
        1221,
        1222,
        1223,
        1224,
        1227,
        1232,
        1233,
        1234,
        1235,
        1238,
        1239,
        1240,
        1247,
        1248,
        1249,
        1250,
        1252,
        1253,
        1254,
        1255,
        1260,
        1262,
        1263,
        1266,
        1267,
        1268,
        1269,
        1275,
        1276,
        1277,
        1278,
        1281,
        1283,
        1284,
        1286,
        1287,
        1289,
        1290,
        1291,
        1292,
        1293,
        1295,
        1297,
        1298,
        1299,
        1300,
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
