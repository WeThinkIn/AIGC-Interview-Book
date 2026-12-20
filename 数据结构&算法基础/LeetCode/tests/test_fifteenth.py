"""Check CN examples and independent oracles for 1401 to 1500."""

import sys, unittest, random, math, re, string
from copy import deepcopy
from itertools import combinations, product, groupby, chain
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch
from test_hot100 import tree, TreeNode

BATCH = Batch("fifteenth", dict(TreeNode=TreeNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from test_tenth import segments
from operator import xor
from functools import reduce


def design(t, n, fn, names, params):
    obj = fn(*deepcopy(params[0]))
    if n == 1472:
        left = [params[0][0]]
        right = []
    elif n == 1476:
        grid = deepcopy(params[0][0])
    else:
        parent = params[0][1]
    output = [None]
    for method, row in zip(names[1:], params[1:], strict=True):
        want = None
        if method == "visit":
            left.append(row[0])
            right = []
        elif method == "back":
            for _ in range(min(row[0], len(left) - 1)):
                right.append(left.pop())
            want = left[-1]
        elif method == "forward":
            for _ in range(min(row[0], len(right))):
                left.append(right.pop())
            want = left[-1]
        elif method == "getValue":
            want = grid[row[0]][row[1]]
        elif method == "updateSubrectangle":
            r, c, u, v, x = row
            for i, j in product(range(r, u + 1), range(c, v + 1)):
                grid[i][j] = x
        elif method == "getKthAncestor":
            want, k = row
            for _ in range(k):
                want = parent[want]
                if want == -1:
                    break
        else:
            raise AssertionError(method)
        got = getattr(obj, method)(*row)
        t.assertEqual(got, want, (method, row))
        output.append(got)
    return output


def diverse(t, values, s):
    @lru_cache(None)
    def solve(nums, last, length):
        best = 0
        for i, count in enumerate(nums):
            if not count or (i == last and length == 2):
                continue
            row = list(nums)
            row[i] -= 1
            best = max(best, 1 + solve(tuple(row), i, 1 if i != last else length + 1))
        return best

    t.assertTrue(set(s) <= set("abc"))
    for c, m in zip("abc", values):
        t.assertLessEqual(s.count(c), m)
        t.assertNotIn(c * 3, s)
    t.assertEqual(len(s), solve(tuple(values), -1, 0))


def seats(houses, cost, m, n, target):
    opts = [range(1, n + 1) if x == 0 else [x] for x in houses]
    best = math.inf
    for colors in product(*opts):
        if sum(1 for _ in groupby(colors)) == target:
            best = min(
                best, sum(cost[i][x - 1] for i, x in enumerate(colors) if not houses[i])
            )
    return -1 if best == math.inf else best


def coloring(n):
    seq = [t for t in product(range(3), repeat=3) if t[0] != t[1] != t[2]]
    allowed = {x: [v for v in seq if all(p != q for p, q in zip(v, x))] for x in seq}
    old = {x: 1 for x in seq}
    for _ in range(n - 1):
        old = {x: sum(old[y] for y in allowed[x]) % 1000000007 for x in seq}
    return sum(old.values()) % 1000000007


def frogs(s):
    active = [""]
    best = 0
    for c in s:
        pos = "croak".index(c)
        if pos == 0:
            active.append("c")
        elif "croak"[:pos] in active:
            active.remove("croak"[:pos])
            if pos < 4:
                active.append("croak"[: pos + 1])
        else:
            return -1
        best = max(best, len(active) - 1)
    return best if len(active) == 1 else -1


def apple(n, edges, has):
    neighbors = [[] for _ in range(n)]
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    want = frozenset(i for i, x in enumerate(has) if x)
    todo = [(0, want - {0}, 0)]
    seen = set()
    for x, remain, d in todo:
        if not remain and x == 0:
            return d
        if (x, remain) in seen:
            continue
        seen.add((x, remain))
        for y in neighbors[x]:
            todo.append((y, remain - {y}, d + 1))


def cut(grid, k):
    def valid(g):
        return any("A" in row for row in g)

    if k == 1:
        return int(valid(grid))
    ans = 0
    for i in range(1, len(grid)):
        if valid(grid[:i]):
            ans += cut(grid[i:], k - 1)
    for j in range(1, len(grid[0])):
        if valid([row[:j] for row in grid]):
            ans += cut([row[j:] for row in grid], k - 1)
    return ans


def darts(points, r):
    best = 1
    for (x, y), (a, b) in combinations(points, 2):
        d = math.hypot(a - x, b - y)
        if d > 2 * r:
            continue
        h = math.sqrt(max(0, r * r - d * d / 4))
        for sign in [-1, 1]:
            u = (x + a) / 2 + sign * (b - y) * h / d
            v = (y + b) / 2 - sign * (a - x) * h / d
            best = max(
                best, sum(math.hypot(i - u, j - v) <= r + 1e-7 for i, j in points)
            )
    return best


def collect_cherries(grid):
    @lru_cache(None)
    def collect(i, j, k):
        if i == len(grid):
            return 0
        return sum(grid[i][c] for c in {j, k}) + max(
            collect(i + 1, u, v)
            for u in range(max(0, j - 1), min(len(grid[i]), j + 2))
            for v in range(max(0, k - 1), min(len(grid[i]), k + 2))
        )

    return collect(0, 0, len(grid[0]) - 1)


def reverse_routes(n, edges):
    for chosen in subsets(range(len(edges))):
        reachable = {0}
        for _ in range(n):
            for i, (x, y) in enumerate(edges):
                if i in chosen:
                    x, y = y, x
                if y in reachable:
                    reachable.add(x)
        if len(reachable) == n:
            return len(chosen)


def rain(t, rains, result):
    states = {frozenset()}
    for lake in rains:
        nxt = set()
        for full in states:
            if lake == 0:
                nxt.update(full - {x} for x in full | {1})
            elif lake not in full:
                nxt.add(full | {lake})
        states = nxt
    t.assertEqual(bool(result), bool(states), rains)
    if not result:
        return
    full = set()
    for lake, x in zip(rains, result, strict=True):
        if lake:
            t.assertEqual(x, -1)
            t.assertNotIn(lake, full)
            full.add(lake)
        else:
            t.assertGreater(x, 0)
            full.discard(x)


def mst(n, edges):
    groups = []
    cheapest = math.inf
    for picks in combinations(range(len(edges)), n - 1):
        price = sum(edges[i][2] for i in picks)
        if price > cheapest:
            continue
        seen = {0}
        for _ in range(n):
            for j in picks:
                x, y, w = edges[j]
                if x in seen or y in seen:
                    seen.update((x, y))
        if len(seen) < n:
            continue
        if price < cheapest:
            cheapest = price
            groups = []
        groups.append(set(picks))
    must = set.intersection(*groups)
    return [sorted(must), sorted(set.union(*groups) - must)]


def semesters(n, rel, k):
    courses = set(range(1, n + 1))
    seen = set()
    todo = [(frozenset(), 0)]
    for done, cost in todo:
        if done == courses:
            return cost
        if done in seen:
            continue
        seen.add(done)
        available = courses - done - {b for a, b in rel if a not in done}
        for choice in subsets(available):
            if 1 <= len(choice) <= k:
                todo.append((done | set(choice), cost + 1))


def check(t, n, fn, args, expected, public):
    a, *others = args
    b, c, d, e, g, h = (others + [None] * 6)[:6]
    if n in (1472, 1476, 1483):
        got = design(t, n, fn, a, b)
        if expected is not None:
            t.assertEqual(got, expected)
        return
    if n == 1448:
        root = tree(a)
        got = fn(root)
        ref = 0
        todo = [(root, [])]
        for node, path in todo:
            ref += all(node.val >= v for v in path)
            for z in (node.left, node.right):
                if z:
                    todo.append((z, path + [node.val]))
    else:
        got = fn(*deepcopy(args))
    if n == 1401:
        ref = any(
            (i - b) ** 2 + (j - c) ** 2 <= a * a
            for i in range(d, g + 1)
            for j in range(e, h + 1)
        )
    elif n == 1403:
        ref = sorted(
            max(
                (x for x in subsets(a) if 2 * sum(x) > sum(a)),
                key=lambda x: (-len(x), sum(x)),
            ),
            reverse=True,
        )
    elif n == 1404:
        x = int(a, 2)
        ref = 0
        while x != 1:
            x = x + 1 if x % 2 else x // 2
            ref += 1
    elif n == 1405:
        return diverse(t, args, got)
    elif n == 1406:

        @lru_cache(None)
        def alice(i, turn):
            if i >= len(a):
                return 0
            scores = [
                alice(j, not turn) + (sum(a[i:j]) if turn else 0)
                for j in range(i + 1, min(len(a), i + 3) + 1)
            ]
            return max(scores) if turn else min(scores)

        diff = alice(0, True) * 2 - sum(a)
        ref = "Alice" if diff > 0 else "Bob" if diff < 0 else "Tie"
    elif n == 1408:
        ref = [x for x in a if any(x != y and y.find(x) >= 0 for y in a)]
    elif n == 1409:
        q = list(range(1, b + 1))
        ref = []
        for x in a:
            ref.append(q.index(x))
            q.remove(x)
            q.insert(0, x)
    elif n == 1410:
        mapping = dict(amp="&", apos="'", quot=chr(34), gt=">", lt="<", frasl="/")
        ref = re.sub(r"&(amp|apos|quot|gt|lt|frasl);", lambda m: mapping[m[1]], a)
    elif n == 1411:
        ref = coloring(a)
    elif n == 1414:
        fib = [1, 2]
        while fib[-1] <= a:
            fib.append(fib[-1] + fib[-2])
        dp = [0]
        for i in range(1, a + 1):
            dp.append(min(dp[i - x] + 1 for x in fib if x <= i))
        ref = dp[-1]
    elif n == 1415:
        words = [
            "".join(p)
            for p in product("abc", repeat=a)
            if all(x != y for x, y in zip(p, p[1:]))
        ]
        ref = words[b - 1] if len(words) >= b else ""
    elif n == 1416:

        @lru_cache(None)
        def f(x):
            if not x:
                return 1
            if x.startswith("0"):
                return 0
            return sum(f(x[i:]) for i in range(1, len(x) + 1) if int(x[:i]) <= b)

        ref = f(a) % 1000000007
    elif n == 1418:
        foods = sorted({r[2] for r in a})
        ref = [["Table"] + foods]
        for x in sorted({r[1] for r in a}, key=int):
            ref.append(
                [x] + [str(sum(i == x and j == y for _, i, j in a)) for y in foods]
            )
    elif n == 1419:
        ref = frogs(a)
    elif n == 1420:
        ref = sum(
            sum(x > max(p[:i], default=0) for i, x in enumerate(p)) == c
            for p in product(range(1, b + 1), repeat=a)
        )
    elif n == 1422:
        ref = max(a[:i].count("0") + a[i:].count("1") for i in range(1, len(a)))
    elif n == 1423:
        ref = max(sum(a[:i]) + sum(a[len(a) - b + i :]) for i in range(b + 1))
    elif n == 1424:
        ref = [
            x
            for k, j, x in sorted(
                (i + j, j, x) for i, row in enumerate(a) for j, x in enumerate(row)
            )
        ]
    elif n == 1425:
        ref = max(
            sum(a[i] for i in row)
            for row in subsets(range(len(a)))
            if row and all(y - x <= b for x, y in zip(row, row[1:]))
        )
    elif n == 1431:
        ref = [x + b >= max(a[:i] + a[i + 1 :]) for i, x in enumerate(a)]
    elif n == 1432:
        vals = [
            int(s)
            for x, y in product(string.digits, repeat=2)
            if not (s := str(a).replace(x, y)).startswith("0")
        ]
        ref = max(vals) - min(vals)
    elif n == 1433:
        ref = all(x <= y for x, y in zip(sorted(a), sorted(b))) or all(
            x >= y for x, y in zip(sorted(a), sorted(b))
        )
    elif n == 1434:
        ref = sum(len(set(row)) == len(a) for row in product(*a))
    elif n == 1436:
        x = a[0][0]
        g = dict(a)
        while x in g:
            x = g[x]
        ref = x
    elif n == 1437:
        ref = all(
            j - i > b for i, j in combinations([i for i, x in enumerate(a) if x], 2)
        )
    elif n == 1438:
        ref = max(len(x) for x in segments(a) if max(x) - min(x) <= b)
    elif n == 1439:
        ref = sorted(sum(row) for row in product(*a))[b - 1]
    elif n == 1441:
        vals = iter(range(1, b + 1))
        stack = []
        for op in got:
            t.assertNotEqual(stack, a)
            if op == "Push":
                stack.append(next(vals))
            else:
                t.assertEqual(op, "Pop")
                stack.pop()
        t.assertEqual(stack, a)
        return
    elif n == 1442:
        ref = sum(
            reduce(xor, a[i:j]) == reduce(xor, a[j:k])
            for i, j, k in combinations(range(len(a) + 1), 3)
        )
    elif n == 1443:
        ref = apple(a, b, c)
    elif n == 1444:
        ref = cut(a, b)
    elif n == 1446:
        ref = max(len(list(g)) for x, g in groupby(a))
    elif n == 1447:
        ref = list({str(Fraction(i, j)) for j in range(2, a + 1) for i in range(1, j)})
    elif n == 1448:
        pass
    elif n == 1449:
        best = [0] + [-1] * b
        for cost in range(1, b + 1):
            best[cost] = max(
                (
                    best[cost - v] * 10 + i
                    for i, v in enumerate(a, 1)
                    if cost >= v and best[cost - v] >= 0
                ),
                default=-1,
            )
        ref = str(max(0, best[b]))
    elif n == 1450:
        ref = sum(c in range(l, r + 1) for l, r in zip(a, b))
    elif n == 1451:
        ref = " ".join(
            w
            for i, w in sorted(
                enumerate(a.lower().split()), key=lambda p: (len(p[1]), p[0])
            )
        ).capitalize()
    elif n == 1452:
        ref = [
            i
            for i, s in enumerate(a)
            if all(i == j or not set(s) <= set(row) for j, row in enumerate(a))
        ]
    elif n == 1453:
        ref = darts(a, b)
    elif n == 1455:
        ref = next((i + 1 for i, x in enumerate(a.split()) if x[: len(b)] == b), -1)
    elif n == 1456:
        ref = max(
            sum(c in "aeiou" for c in a[i : i + b]) for i in range(len(a) - b + 1)
        )
    elif n == 1458:
        ref = max(
            sum(x * y for x, y in zip(l, r))
            for l in subsets(a)
            for r in subsets(b)
            if l and len(l) == len(r)
        )
    elif n == 1460:
        ref = sorted(a) == sorted(b)
    elif n == 1461:
        ref = all("".join(row) in a for row in product("01", repeat=b))
    elif n == 1463:
        ref = collect_cherries(a)
    elif n == 1464:
        ref = max((x - 1) * (y - 1) for x, y in combinations(a, 2))
    elif n == 1465:
        x = sorted([0, a] + c)
        y = sorted([0, b] + d)
        ref = (
            max((i - j) * (k - l) for i, j in zip(x[1:], x) for k, l in zip(y[1:], y))
            % 1000000007
        )
    elif n == 1466:
        ref = reverse_routes(a, b)
    elif n == 1467:
        values = [i for i, k in enumerate(a) for _ in range(k)]
        allpos = set(range(len(values)))
        ref = sum(
            len({values[i] for i in row}) == len({values[i] for i in allpos - set(row)})
            for row in combinations(allpos, len(values) // 2)
        ) / math.comb(len(values), len(values) // 2)
    elif n == 1470:
        ref = list(chain.from_iterable(zip(a[:b], a[b:])))
    elif n == 1471:
        ref = sorted(
            a, key=lambda x: (abs(x - sorted(a)[(len(a) - 1) // 2]), x), reverse=True
        )[:b]
    elif n == 1473:
        ref = seats(*args)
    elif n == 1475:
        ref = [x - next((y for y in a[i + 1 :] if y <= x), 0) for i, x in enumerate(a)]
    elif n == 1477:
        possible = [
            (i, j) for i, j in combinations(range(len(a) + 1), 2) if sum(a[i:j]) == b
        ]
        ref = min(
            (j - i + l - k for (i, j), (k, l) in combinations(possible, 2) if j <= k),
            default=-1,
        )
    elif n == 1478:
        ref = min(
            sum(min(abs(x - y) for y in loc) for x in a) for loc in combinations(a, b)
        )
    elif n == 1480:
        ref = [sum(a[:i]) for i in range(1, len(a) + 1)]
    elif n == 1481:
        ref = min(len(set(l)) for l in combinations(a, len(a) - b))
    elif n == 1482:

        def ok(day):
            return (
                sum(
                    len(list(g)) // c
                    for yes, g in groupby(a, key=lambda x: x <= day)
                    if yes
                )
                >= b
            )

        ref = next((day for day in sorted(a) if ok(day)), -1)
    elif n == 1486:
        ref = reduce(xor, [b + 2 * i for i in range(a)])
    elif n == 1487:
        ref = []
        for name in a:
            j = 1
            val = name
            while val in ref:
                val = f"{name}({j})"
                j += 1
            ref.append(val)
    elif n == 1488:
        return rain(t, a, got)
    elif n == 1489:
        ref = mst(a, b)
        got = list(map(sorted, got))
        expected = list(map(sorted, expected)) if expected is not None else None
    elif n == 1491:
        ref = sum(sorted(a)[1:-1]) / (len(a) - 2)
    elif n == 1492:
        values = [i for i in range(1, a + 1) if a % i == 0]
        ref = values[b - 1] if len(values) >= b else -1
    elif n == 1493:
        ref = max(
            (
                len(list(z))
                for i in range(len(a))
                for v, z in groupby(a[:i] + a[i + 1 :])
                if v
            ),
            default=0,
        )
    elif n == 1494:
        ref = semesters(a, b, c)
    elif n == 1496:
        x = y = 0
        path = [(0, 0)]
        for c in a:
            x += (c == "E") - (c == "W")
            y += (c == "N") - (c == "S")
            path.append((x, y))
        ref = len(path) != len(set(path))
    elif n == 1497:

        def possible(row):
            if not row:
                return True
            return any(
                (row[0] + row[i]) % b == 0 and possible(row[1:i] + row[i + 1 :])
                for i in range(1, len(row))
            )

        ref = possible(a)
    elif n == 1498:
        ref = sum(min(x) + max(x) <= b for x in subsets(a) if x)
    elif n == 1499:
        ref = max(
            y + v + abs(x - u)
            for (x, y), (u, v) in combinations(a, 2)
            if abs(x - u) <= b
        )
    else:
        raise AssertionError(n)
    if n in (1408, 1447, 1471):
        t.assertCountEqual(got, ref)
        if expected is not None:
            t.assertCountEqual(got, expected)
    elif n in (1467, 1491):
        t.assertAlmostEqual(got, ref, places=8)
        if expected is not None:
            t.assertLessEqual(abs(expected - got), 1e-5)
    else:
        t.assertEqual(got, ref, args)
        if expected is not None:
            t.assertEqual(got, expected, args)


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def nums(k, lo=1, hi=10):
        return [ri(lo, hi) for _ in range(k)]

    def word(k, chars="abc"):
        return "".join(r.choices(chars, k=k))

    for _ in range(82):
        size = ri(3, 9)
        a = nums(size)
        m, h = ri(2, 4), ri(2, 4)
        if n == 1401:
            x1, x2 = sorted(r.sample(range(-6, 7), 2))
            y1, y2 = sorted(r.sample(range(-6, 7), 2))
            yield [ri(1, 6), ri(-8, 8), ri(-8, 8), x1, y1, x2, y2]
        elif n == 1403:
            yield [a]
        elif n == 1404:
            yield ["1" + word(ri(0, 32), "01")]
        elif n == 1405:
            yield [ri(0, 5), ri(0, 5), ri(1, 5)]
        elif n == 1406:
            yield [nums(size, -10, 10)]
        elif n == 1408:
            yield [sorted(set(word(ri(1, 9)) for _ in a))]
        elif n == 1409:
            yield [nums(size, 1, size), size]
        elif n == 1410:
            yield [
                "".join(
                    r.choices(
                        [
                            "&lt;",
                            "&gt;",
                            "&quot;",
                            "&amp;",
                            "&apos;",
                            "&frasl;",
                            "&amp;lt;",
                            "&&",
                            "&amp",
                            "fake;",
                        ],
                        k=10,
                    )
                )
            ]
        elif n == 1411:
            yield [ri(1, 10)]
        elif n == 1414:
            yield [ri(1, 500)]
        elif n == 1415:
            yield [ri(1, 7), ri(1, 100)]
        elif n == 1416:
            yield [
                word(1, "123456789") + word(ri(1, 20), "0000123456789"),
                r.choice([1, 9, 10, 300, ri(1, 10**9)]),
            ]
        elif n == 1418:
            yield [[[word(3), str(ri(1, 12)), word(ri(1, 3), "AaB")] for v in a]]
        elif n == 1419:
            queue = ["croak"] * ri(1, 7)
            s = ""
            while queue:
                i = r.randrange(len(queue))
                s += queue[i][0]
                queue[i] = queue[i][1:]
                if not queue[i]:
                    queue.pop(i)
            if ri(0, 2) == 0:
                s = s[: -ri(1, 4)]
            elif ri(0, 2) == 0:
                s = "".join(r.sample(s, len(s)))
            yield [s]
        elif n == 1420:
            yield [ri(1, 5), ri(1, 5), ri(0, 5)]
        elif n == 1422:
            yield [word(size, "01")]
        elif n == 1423:
            yield [a, ri(1, size)]
        elif n == 1424:
            yield [[nums(ri(1, 8)) for i in a]]
        elif n == 1425:
            yield [nums(size, -10, 10), ri(1, size)]
        elif n == 1431:
            yield [a, ri(1, 10)]
        elif n == 1432:
            yield [ri(1, 10**8)]
        elif n == 1433:
            yield [word(size), word(size)]
        elif n == 1434:
            yield [[r.sample(range(1, 7), ri(1, 4)) for i in range(ri(1, 5))]]
        elif n == 1436:
            order = [[str(i), str(i + 1)] for i in range(size)]
            r.shuffle(order)
            yield [order]
        elif n == 1437:
            yield [nums(size, 0, 1), ri(0, size)]
        elif n == 1438:
            yield [a, ri(0, 8)]
        elif n == 1439:
            yield [[sorted(nums(h)) for _ in range(m)], ri(1, min(200, h**m))]
        elif n == 1441:
            yield [sorted(r.sample(range(1, 19), size)), 18]
        elif n == 1442:
            yield [a]
        elif n in (1443, 1466):
            ids = r.sample(range(size), size)
            edges = [sorted([ids[i], r.choice(ids[:i])]) for i in range(1, size)]
            if n == 1443:
                yield [size, edges, [bool(ri(0, 1)) for i in a]]
            else:
                yield [size, [e[:: r.choice([-1, 1])] for e in edges]]
        elif n == 1444:
            yield [[word(h, "A.") for i in range(m)], ri(1, 5)]
        elif n == 1446:
            yield [word(ri(1, 20))]
        elif n == 1447:
            yield [ri(1, 15)]
        elif n == 1448:
            yield [nums(size, -9, 9)]
        elif n == 1449:
            yield [nums(9, 1, 8), ri(1, 35)]
        elif n == 1450:
            yield [a, [x + ri(0, 8) for x in a], ri(1, 20)]
        elif n == 1451:
            yield [" ".join(word(ri(1, 8)) for _ in a).capitalize()]
        elif n == 1452:
            yield (
                [
                    [str(v) for v in x]
                    for x in sorted(
                        set(tuple(sorted(r.sample(range(8), ri(1, 5)))) for _ in a)
                    )
                ],
            )
        elif n == 1453:
            yield [
                [
                    list(p)
                    for p in r.sample(list(product(range(-6, 7), repeat=2)), size)
                ],
                ri(1, 6),
            ]
        elif n == 1455:
            yield [" ".join(word(ri(1, 7)) for i in a), word(ri(1, 4))]
        elif n == 1456:
            yield [word(size, "aeioucdf"), ri(1, size)]
        elif n == 1458:
            yield [nums(m + 2, -10, 10), nums(h + 2, -10, 10)]
        elif n == 1460:
            yield [a, r.sample(a, size) if ri(0, 1) else nums(size)]
        elif n == 1461:
            yield [word(ri(1, 60), "01"), ri(1, 6)]
        elif n == 1463:
            yield [[nums(h, 0, 20) for _ in range(m)]]
        elif n == 1464:
            yield [a]
        elif n == 1465:
            yield [12, 12, r.sample(range(1, 12), m), r.sample(range(1, 12), h)]
        elif n == 1467:
            balls = nums(ri(1, 4), 1, 3)
            if sum(balls) % 2:
                balls[0] += 1
            yield [balls]
        elif n == 1470:
            yield [nums(2 * size), size]
        elif n == 1471:
            yield [nums(size, -15, 15), ri(1, size)]
        elif n in (1472, 1476, 1483):
            if n == 1472:
                ops, ps = ["BrowserHistory"], [["home.cn"]]
            elif n == 1476:
                ops, ps = ["SubrectangleQueries"], [[[nums(h) for i in range(m)]]]
            else:
                order = [0] + r.sample(range(1, size), size - 1)
                parents = [-1] * size
                for i in range(1, size):
                    parents[order[i]] = r.choice(order[:i])
                ops, ps = ["TreeAncestor"], [[size, parents]]
            for i in range(36):
                if n == 1472:
                    name = r.choice(["visit", "back", "forward"])
                    p = [word(5) + ".cn"] if name == "visit" else [ri(1, 7)]
                elif n == 1476:
                    if ri(0, 1):
                        name = "updateSubrectangle"
                        (x, u), (y, v) = (
                            sorted(nums(2, 0, m - 1)),
                            sorted(nums(2, 0, h - 1)),
                        )
                        p = [x, y, u, v, ri(1, 100)]
                    else:
                        name = "getValue"
                        p = [ri(0, m - 1), ri(0, h - 1)]
                else:
                    name = "getKthAncestor"
                    p = [ri(0, size - 1), ri(1, size)]
                ops.append(name)
                ps.append(p)
            yield [ops, ps]
        elif n == 1473:
            m = ri(1, 7)
            h = ri(1, 4)
            yield [
                [0 if ri(0, 1) else ri(1, h) for i in range(m)],
                [nums(h, 1, 8) for _ in range(m)],
                m,
                h,
                ri(1, m),
            ]
        elif n == 1475:
            yield [a]
        elif n == 1477:
            yield [nums(size, 1, 5), ri(1, 10)]
        elif n == 1478:
            yield [r.sample(range(1, 100), size), ri(1, size)]
        elif n == 1480:
            yield [nums(size, -100, 100)]
        elif n == 1481:
            yield [a, ri(0, size)]
        elif n == 1482:
            yield [a, ri(1, size), ri(1, size)]
        elif n == 1486:
            yield [ri(1, 500), ri(0, 1000)]
        elif n == 1487:
            yield [
                r.choices(
                    ["a", "a(1)", "a(2)", "a(1)(1)", "b", "b(3)", "B", "(1)"], k=22
                )
            ]
        elif n == 1488:
            yield [r.choices([0, 0, 1, 2, 3, 4], k=ri(1, 13))]
        elif n == 1489:
            u = ri(2, 6)
            edges = {(ri(0, i - 1), i) for i in range(1, u)}
            edges.update((i, j) for i, j in combinations(range(u), 2) if ri(1, 3) == 1)
            yield [u, [[i, j, ri(1, 4)] for i, j in sorted(edges)]]
        elif n == 1491:
            yield [r.sample(range(1000, 8000), size)]
        elif n == 1492:
            z = ri(1, 500)
            yield [z, ri(1, min(z, 18))]
        elif n == 1493:
            yield [nums(size, 0, 1)]
        elif n == 1494:
            v = ri(1, 7)
            order = r.sample(range(1, v + 1), v)
            yield [
                v,
                [[i, j] for i, j in combinations(order, 2) if ri(0, 3) == 0],
                ri(1, v),
            ]
        elif n == 1496:
            yield [word(size, "NSEW")]
        elif n == 1497:
            yield [nums(2 * h, -7, 7), ri(1, 8)]
        elif n == 1498:
            yield [a, ri(1, 25)]
        elif n == 1499:
            x = sorted(r.sample(range(-25, 25), size))
            yield [
                [[v, ri(-20, 20)] for v in x],
                min(y - z for z, y in zip(x, x[1:])) + ri(0, 7),
            ]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1401,
        1403,
        1404,
        1405,
        1406,
        1408,
        1409,
        1410,
        1411,
        1414,
        1415,
        1416,
        1418,
        1419,
        1420,
        1422,
        1423,
        1424,
        1425,
        1431,
        1432,
        1433,
        1434,
        1436,
        1437,
        1438,
        1439,
        1441,
        1442,
        1443,
        1444,
        1446,
        1447,
        1448,
        1449,
        1450,
        1451,
        1452,
        1453,
        1455,
        1456,
        1458,
        1460,
        1461,
        1463,
        1464,
        1465,
        1466,
        1467,
        1470,
        1471,
        1472,
        1473,
        1475,
        1476,
        1477,
        1478,
        1480,
        1481,
        1482,
        1483,
        1486,
        1487,
        1488,
        1489,
        1491,
        1492,
        1493,
        1494,
        1496,
        1497,
        1498,
        1499,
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
