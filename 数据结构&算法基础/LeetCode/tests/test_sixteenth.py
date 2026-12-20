"""Check CN examples and independent oracles for 1501 to 1600."""

import sys, unittest, random, math, re, bisect, heapq, string
from collections import Counter, deque, defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product, groupby, chain
from pathlib import Path
from functools import lru_cache

from local_batch import Batch
from test_hot100 import tree, TreeNode

BATCH = Batch("sixteenth", dict(TreeNode=TreeNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from test_tenth import segments, blocks
from functools import reduce
from operator import and_
from datetime import datetime


def swapmin(a, k):
    todo = [(a, 0)]
    seen = {a}
    for x, cost in todo:
        if cost >= k:
            continue
        for i in range(len(x) - 1):
            y = x[:i] + x[i : i + 2][::-1] + x[i + 2 :]
            if y not in seen:
                seen.add(y)
                todo.append((y, cost + 1))
    return min(seen)


def subtrees(n, edges, labels):
    graph = [set() for _ in range(n)]
    for x, y in edges:
        graph[x].add(y)
        graph[y].add(x)
    ans = [0] * n
    for x in range(n):
        path = [(x, -1)]
        for z, p in path:
            if not z:
                while z != -1:
                    ans[z] += labels[z] == labels[x]
                    z = next(prev for q, prev in path if q == z)
                break
            path.extend((y, z) for y in graph[z] if y != p)
    return ans


def leafpairs(values, d):
    root = tree(values)
    q = [(root, [])]
    leaves = []
    for x, p in q:
        if not x.left and not x.right:
            leaves.append(set(p + [x]))
        for y in (x.left, x.right):
            if y:
                q.append((y, p + [x]))
    return sum(len(a ^ b) <= d for a, b in combinations(leaves, 2))


def compress(s):
    ans = 0
    for c, g in groupby(s):
        k = len(list(g))
        ans += 1 + (len(str(k)) if k > 1 else 0)
    return ans


def route(a, b):
    @lru_cache(None)
    def walk(seq, i):
        row, other = (a, b) if seq == 0 else (b, a)
        if i == len(row):
            return 0
        x = row[i]
        best = walk(seq, i + 1)
        if x in other:
            best = max(best, walk(seq ^ 1, other.index(x) + 1))
        return x + best

    return max(walk(0, 0), walk(1, 0)) % 1000000007


def parentheses(s):
    q = [(0, 0, 0)]
    seen = set()
    while q:
        dist, i, need = heapq.heappop(q)
        if (i, need) in seen or need > len(s) * 2 + 2:
            continue
        if i == len(s) and not need:
            return dist
        seen.add((i, need))
        for c, v in [("(", need + 2), (")", need - 1)]:
            if v < 0 or (c == "(" and need % 2):
                continue
            if s[i : i + 1] == c:
                heapq.heappush(q, (dist, i + 1, v))
            heapq.heappush(q, (dist + 1, i, v))


def stick(n, order):
    ends = [0, n]
    total = 0
    for x in order:
        p = bisect.bisect(ends, x)
        total += ends[p] - ends[p - 1]
        ends.insert(p, x)
    return total


@lru_cache(None)
def coins(a):
    if not a:
        return 0
    return max(
        sorted(a[i] for i in selected)[1]
        + coins(tuple(x for i, x in enumerate(a) if i not in selected))
        for selected in combinations(range(len(a)), 3)
    )


def stone(a):
    @lru_cache(None)
    def cost(row):
        best = 0
        for i in range(1, len(row)):
            l, r = row[:i], row[i:]
            if sum(l) <= sum(r):
                best = max(best, sum(l) + cost(l))
            if sum(r) <= sum(l):
                best = max(best, sum(r) + cost(r))
        return best

    return cost(tuple(a))


def island(grid):
    land = {(i, j) for i, r in enumerate(grid) for j, x in enumerate(r) if x}
    for count in range(3):
        for cut in combinations(land, count):
            if len(list(blocks(land - set(cut)))) != 1:
                return count


def shape(a):
    if not a:
        return ()
    return (a[0], shape([x for x in a if x < a[0]]), shape([x for x in a if x > a[0]]))


@lru_cache(None)
def shapes(n):
    return Counter(shape(v) for v in permutations(range(1, n + 1)))


def connect(n, edges):
    def ok(rows, user):
        seen = {1}
        for _ in range(n):
            for kind, x, y in rows:
                if kind in (3, user) and (x in seen or y in seen):
                    seen.update([x, y])
        return len(seen) == n

    return next(
        (len(edges) - len(gr) for gr in subsets(edges) if ok(gr, 1) and ok(gr, 2)), -1
    )


def printer(grid):
    positions = defaultdict(list)
    for i, r in enumerate(grid):
        for j, x in enumerate(r):
            positions[x].append((i, j))
    cells = {}
    for x, row in positions.items():
        ii, jj = zip(*row)
        cells[x] = list(
            product(range(min(ii), max(ii) + 1), range(min(jj), max(jj) + 1))
        )
    for order in permutations(positions):
        painted = [[0] * len(row) for row in grid]
        for c in order:
            for i, j in cells[c]:
                painted[i][j] = c
        if painted == grid:
            return True
    return False


def edge_cover(a):
    n = len(a[0])
    full = (1 << n) - 1

    @lru_cache(None)
    def solve(i, mask):
        if i == len(a):
            return 0 if mask == full else math.inf
        return min(
            sum(a[i][j] for j in subset)
            + solve(i + 1, mask | sum(1 << j for j in subset))
            for subset in subsets(range(n))
            if subset
        )

    return solve(0, 0)


def check(t, n, fn, args, expected, public):
    a, *rest = args
    b, c, d, e = (rest + [None] * 4)[:4]
    got = fn(tree(a), b) if n == 1530 else fn(*deepcopy(args))
    if n == 1502:
        x = sorted(a)
        ref = len({p - q for p, q in zip(x, x[1:])}) == 1
    elif n == 1503:
        ants = [(2 * x, -1) for x in b] + [(2 * x, 1) for x in c]
        for i in range(2 * a + 1):
            ants = [(p, v) for p, v in ants if (p, v) not in ((0, -1), (2 * a, 1))]
            if not ants:
                ref = i // 2
                break
            land = [p + v for p, v in ants]
            ants = [(p + v, -v if land.count(p + v) == 2 else v) for p, v in ants]
    elif n == 1504:
        ref = sum(
            all(a[x][y] for x in range(i, u) for y in range(j, v))
            for i, u in combinations(range(len(a) + 1), 2)
            for j, v in combinations(range(len(a[0]) + 1), 2)
        )
    elif n == 1505:
        ref = swapmin(a, b)
    elif n == 1507:
        ref = datetime.strptime(re.sub("st |rd |th |nd ", " ", a), "%d %b %Y").strftime(
            "%Y-%m-%d"
        )
    elif n == 1508:
        ref = sum(sorted(sum(x) for x in segments(a))[c - 1 : d]) % 1000000007
    elif n == 1509:
        ref = min(max(row) - min(row) for row in combinations(a, max(1, len(a) - 3)))
    elif n == 1510:
        win = [False]
        for i in range(1, a + 1):
            win.append(any(not win[i - j * j] for j in range(1, math.isqrt(i) + 1)))
        ref = win[a]
    elif n == 1512:
        ref = sum(x == y for x, y in combinations(a, 2))
    elif n == 1513:
        ref = sum("0" not in s for s in segments(a))
    elif n == 1514:
        g = [[0.0] * a for _ in range(a)]
        for (u, v), w in zip(b, c):
            g[u][v] = g[v][u] = w
        for k, u, v in product(range(a), repeat=3):
            g[u][v] = max(g[u][v], g[u][k] * g[k][v])
        ref = g[d][e]
    elif n == 1515:
        x = sum(p for p, q in a) / len(a)
        y = sum(q for p, q in a) / len(a)
        ref = sum(math.hypot(p - x, q - y) for p, q in a)
    elif n == 1518:
        ref = a
        while a >= b:
            extra, a = divmod(a, b)
            ref += extra
            a += extra
    elif n == 1519:
        ref = subtrees(a, b, c)
    elif n == 1521:
        ref = min(abs(reduce(and_, row) - b) for row in segments(a))
    elif n == 1523:
        ref = sum(x % 2 for x in range(a, b + 1))
    elif n == 1524:
        ref = sum(sum(row) % 2 for row in segments(a))
    elif n == 1525:
        ref = sum(len(set(a[:i])) == len(set(a[i:])) for i in range(1, len(a)))
    elif n == 1526:
        ref = sum(
            sum(1 for yes, g in groupby(a, lambda v: v >= k) if yes)
            for k in range(1, max(a) + 1)
        )
    elif n == 1528:
        ref = "".join(x for y, x in sorted(zip(b, a)))
    elif n == 1529:
        row = ["0"] * len(a)
        ref = 0
        for i, x in enumerate(a):
            if row[i] != x:
                ref += 1
                for j in range(i, len(a)):
                    row[j] = str(1 - int(row[j]))
    elif n == 1530:
        ref = leafpairs(a, b)
    elif n == 1531:
        ref = min(compress(row) for row in subsets(a) if len(row) + b >= len(a))
    elif n == 1534:
        ref = sum(
            abs(i - j) <= b and abs(j - k) <= c and abs(k - i) <= d
            for i, j, k in combinations(a, 3)
        )
    elif n == 1535:
        q = deque(a)
        last = None
        count = 0
        while count < b:
            x, y = q.popleft(), q.popleft()
            q.appendleft(max(x, y))
            q.append(min(x, y))
            count = count + 1 if last == q[0] else 1
            last = q[0]
        ref = last
    elif n == 1536:
        ref = min(
            (
                sum(i > j for i, j in combinations(p, 2))
                for p in permutations(range(len(a)))
                if all(not any(a[i][k + 1 :]) for k, i in enumerate(p))
            ),
            default=-1,
        )
    elif n == 1537:
        ref = route(a, b)
    elif n == 1539:
        ref = [x for x in range(1, a[-1] + b + 1) if x not in a][b - 1]
    elif n == 1541:
        ref = parentheses(a)
    elif n == 1542:
        ref = max(
            len(row)
            for row in segments(a)
            if sum(k % 2 for k in Counter(row).values()) <= 1
        )
    elif n == 1544:
        ref = a
        while True:
            i = next(
                (j for j in range(len(ref) - 1) if ref[j] == ref[j + 1].swapcase()), -1
            )
            if i < 0:
                break
            ref = ref[:i] + ref[i + 2 :]
    elif n == 1545:
        s = "0"
        for _ in range(a - 1):
            s += "1" + s[::-1].translate(str.maketrans("01", "10"))
        ref = s[b - 1]
    elif n == 1546:
        dp = [0]
        for i in range(1, len(a) + 1):
            dp.append(max([dp[-1]] + [dp[j] + 1 for j in range(i) if sum(a[j:i]) == b]))
        ref = dp[-1]
    elif n == 1547:
        ref = min(stick(a, p) for p in permutations(b))
    elif n == 1550:
        ref = any(all(x % 2 for x in a[i : i + 3]) for i in range(len(a) - 2))
    elif n == 1551:
        ref = sum(abs(x - a) for x in range(1, 2 * a, 2)) // 2
    elif n == 1552:
        ref = max(
            min(abs(x - y) for x, y in combinations(row, 2))
            for row in combinations(a, b)
        )
    elif n == 1553:
        dp = [0]
        for i in range(1, a + 1):
            dp.append(1 + min([dp[-1]] + [dp[i // j] for j in (2, 3) if i % j == 0]))
        ref = dp[-1]
    elif n == 1556:
        rev = str(a)[::-1]
        ref = ".".join(rev[i : i + 3] for i in range(0, len(rev), 3))[::-1]
    elif n == 1557:

        def ok(v):
            reach = set(v)
            for _ in range(a):
                reach.update(y for x, y in b if x in reach)
            return len(reach) == a

        ref = list(next(v for v in subsets(range(a)) if ok(v)))
    elif n == 1558:
        row = list(a)
        ref = 0
        while any(row):
            ref += sum(v % 2 for v in row)
            row = [v // 2 for v in row]
            if any(row):
                ref += 1
    elif n == 1559:
        ref = False
        for value in set(chain.from_iterable(a)):
            for group in blocks(
                (i, j) for i, r in enumerate(a) for j, v in enumerate(r) if v == value
            ):
                edges = sum(
                    abs(i - u) + abs(j - v) == 1
                    for (i, j), (u, v) in combinations(group, 2)
                )
                if edges >= len(group):
                    ref = True
    elif n == 1560:
        counts = Counter(b[:1])
        for x, y in zip(b, b[1:]):
            while x != y:
                x = x % a + 1
                counts[x] += 1
        ref = sorted(k for k, v in counts.items() if v == max(counts.values()))
    elif n == 1561:
        ref = coins(tuple(a))
    elif n == 1562:
        arr = [0] * len(a)
        ref = -1
        for i, x in enumerate(a, 1):
            arr[x - 1] = 1
            if any(v and len(list(g)) == b for v, g in groupby(arr)):
                ref = i
    elif n == 1563:
        ref = stone(a)
    elif n == 1566:
        ref = any(
            a[i : i + b] * c == a[i : i + b * c] for i in range(len(a) - b * c + 1)
        )
    elif n == 1567:
        ref = max((len(row) for row in segments(a) if math.prod(row) > 0), default=0)
    elif n == 1568:
        ref = island(a)
    elif n == 1569:
        ref = shapes(len(a))[shape(a)] - 1
    elif n == 1572:
        ref = sum(
            x
            for i, row in enumerate(a)
            for j, x in enumerate(row)
            if i == j or i + j == len(a) - 1
        )
    elif n == 1573:
        ref = sum(
            a[:i].count("1") == a[i:j].count("1") == a[j:].count("1")
            for i, j in combinations(range(1, len(a)), 2)
        )
    elif n == 1575:
        ways = [[0] * len(a) for _ in range(d + 1)]
        ways[0][b] = 1
        for i, row in enumerate(ways):
            for u, x in enumerate(row):
                for v, y in enumerate(a):
                    step = i + abs(a[u] - y)
                    if u != v and step <= d:
                        ways[step][v] += x
        ref = sum(row[c] for row in ways) % 1000000007
    elif n == 1576:
        t.assertEqual(len(a), len(got))
        t.assertTrue(
            all(x in string.ascii_lowercase and y in (x, "?") for x, y in zip(got, a))
        )
        t.assertTrue(all(x != y for x, y in zip(got, got[1:])))
        return
    elif n == 1577:
        ref = sum(
            x * x == y * z
            for l, r in ((a, b), (b, a))
            for x in l
            for y, z in combinations(r, 2)
        )
    elif n == 1578:
        ref = min(
            sum(b[i] for i in range(len(a)) if i not in keep)
            for keep in subsets(range(len(a)))
            if all(a[x] != a[y] for x, y in zip(keep, keep[1:]))
        )
    elif n == 1579:
        ref = connect(a, b)
    elif n == 1582:
        ref = sum(
            x == 1 and sum(row) == 1 and sum(t[j] for t in a) == 1
            for row in a
            for j, x in enumerate(row)
        )
    elif n == 1583:
        mate = {i: j for x, y in c for i, j in ((x, y), (y, x))}
        ref = sum(
            any(
                b[x].index(y) < b[x].index(mate[x])
                and b[y].index(x) < b[y].index(mate[y])
                for y in b[x]
            )
            for x in range(a)
        )
    elif n == 1584:
        labels = list(range(len(a)))
        ref = 0
        for w, i, j in sorted(
            (sum(abs(x - y) for x, y in zip(a[i], a[j])), i, j)
            for i, j in combinations(range(len(a)), 2)
        ):
            if labels[i] != labels[j]:
                ref += w
                labels = [x if x != labels[j] else labels[i] for x in labels]
    elif n == 1585:
        seen = {a}
        q = [a]
        for x in q:
            if b in seen:
                break
            for i, j in combinations(range(len(a) + 1), 2):
                y = x[:i] + "".join(sorted(x[i:j])) + x[j:]
                if y not in seen:
                    seen.add(y)
                    q.append(y)
        ref = b in seen
    elif n == 1588:
        ref = sum(sum(row) for row in segments(a) if len(row) % 2)
    elif n == 1589:
        ref = (
            max(sum(sum(p[l : r + 1]) for l, r in b) for p in permutations(a))
            % 1000000007
        )
    elif n == 1590:
        ref = min(
            (
                j - i
                for i in range(len(a) + 1)
                for j in range(i, len(a) + 1)
                if j - i < len(a) and (sum(a) - sum(a[i:j])) % b == 0
            ),
            default=-1,
        )
    elif n == 1591:
        ref = printer(a)
    elif n == 1592:
        words = a.split()
        gap = 0
        while len(words) > 1 and len((" " * (gap + 1)).join(words)) <= len(a):
            gap += 1
        ref = (" " * gap).join(words).ljust(len(a))
    elif n == 1593:
        ref = 0
        for cuts in subsets(range(1, len(a))):
            parts = [a[i:j] for i, j in zip((0,) + cuts, cuts + (len(a),))]
            if len(parts) == len(set(parts)):
                ref = max(ref, len(parts))
    elif n == 1594:

        def all_paths(i, j):
            if i == len(a) - 1 and j == len(a[0]) - 1:
                return [a[i][j]]
            return [
                a[i][j] * v
                for u, w in ((i + 1, j), (i, j + 1))
                if u < len(a) and w < len(a[0])
                for v in all_paths(u, w)
            ]

        v = max(all_paths(0, 0))
        ref = v % 1000000007 if v >= 0 else -1
    elif n == 1595:
        ref = edge_cover(a)
    elif n == 1598:
        path = []
        for op in a:
            if op == "../":
                if path:
                    path.pop()
            elif op != "./":
                path.append(op)
        ref = len(path)
    elif n == 1599:
        q = 0
        profit = 0
        allprofits = [0]
        while len(allprofits) <= len(a) or q > 0:
            i = len(allprofits) - 1
            if i < len(a):
                q += a[i]
            ride = min(4, q)
            profit += b * ride - c
            q -= ride
            allprofits.append(profit)
        ref = allprofits.index(max(allprofits)) or -1
    else:
        raise AssertionError(n)
    if n in (1514, 1515):
        t.assertLessEqual(abs(got - ref), 1e-6)
        if expected is not None:
            t.assertLessEqual(abs(got - expected), 1e-5)
    elif n == 1557:
        t.assertCountEqual(got, ref)
        if expected is not None:
            t.assertCountEqual(got, expected)
    else:
        t.assertEqual(got, ref, args)
        if expected is not None:
            t.assertEqual(got, expected, args)


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def nums(k, l=1, u=9):
        return [ri(l, u) for _ in range(k)]

    def word(k, chars="abc"):
        return "".join(r.choices(chars, k=k))

    for _ in range(80 if n != 1515 else 28):
        size = ri(3, 9)
        m, h = ri(1, 5), ri(1, 5)
        a = nums(size)
        if n == 1502:
            yield [
                nums(size, -8, 8)
                if ri(0, 1)
                else r.sample(range(1, 1 + size * 3, 3), size)
            ]
        elif n == 1503:
            loc = r.sample(range(size + 1), ri(1, size + 1))
            pos = ri(0, len(loc))
            yield [size, loc[:pos], loc[pos:]]
        elif n in (1504, 1568, 1582):
            yield [[nums(h, 0, 1) for _ in range(m)]]
        elif n == 1505:
            yield [word(1, "123") + word(ri(1, 6), "0123"), ri(1, 10)]
        elif n == 1507:
            day = ri(1, 28)
            suffix = (
                "th"
                if 11 <= day <= 13
                else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
            )
            yield [
                str(day)
                + suffix
                + " "
                + r.choice("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
                + " "
                + str(ri(1900, 2100))
            ]
        elif n == 1508:
            yield [a, size, *sorted(nums(2, 1, size * (size + 1) // 2))]
        elif n == 1509:
            yield [nums(size, -30, 30)]
        elif n == 1510:
            yield [ri(1, 500)]
        elif n == 1512:
            yield [a]
        elif n in (1513, 1529, 1573):
            yield [word(ri(3, 24), "01")]
        elif n == 1514:
            edges = [
                list(p) for p in combinations(range(size), 2) if ri(0, 2) == 1
            ] or [[0, 1]]
            yield [
                size,
                edges,
                [ri(0, 10) / 10 for v in edges],
                *r.sample(range(size), 2),
            ]
        elif n == 1515:
            pos = [[ri(0, 100), ri(0, 100)] for i in range(m)]
            yield [pos + [[100 - x, 100 - y] for x, y in pos] + [[50, 50]] * ri(0, 2)]
        elif n == 1518:
            yield [ri(1, 100), ri(2, 18)]
        elif n == 1519:
            nodes0 = [0] + r.sample(range(1, size), size - 1)
            yield [
                size,
                [[nodes0[i], r.choice(nodes0[:i])] for i in range(1, size)],
                word(size),
            ]
        elif n == 1521:
            yield [nums(size, 1, 5000), ri(0, 5000)]
        elif n == 1523:
            yield sorted(nums(2, 0, 800))
        elif n in (1524, 1526, 1550, 1588):
            yield [a]
        elif n in (1525, 1593):
            yield [word(size)]
        elif n == 1528:
            yield [word(size), r.sample(range(size), size)]
        elif n == 1530:
            yield [a, ri(1, 10)]
        elif n == 1531:
            yield [word(size), ri(0, size)]
        elif n == 1534:
            yield [a, *nums(3, 0, 9)]
        elif n == 1535:
            yield [r.sample(range(1, 100), size), ri(1, 30)]
        elif n == 1536:
            yield [[nums(m, 0, 1) for _ in range(m)]]
        elif n == 1537:
            yield [
                sorted(r.sample(range(1, 15), size)),
                sorted(r.sample(range(1, 15), m + 2)),
            ]
        elif n == 1539:
            yield [sorted(r.sample(range(1, 25), size)), ri(1, 22)]
        elif n == 1541:
            yield [word(size, "()")]
        elif n == 1542:
            yield [word(ri(1, 20), "012345")]
        elif n == 1544:
            yield [word(ri(1, 22), "abcABC")]
        elif n == 1545:
            yield [size, ri(1, 2**size - 1)]
        elif n == 1546:
            yield [nums(size, -5, 4), ri(0, 10)]
        elif n == 1547:
            yield [25, r.sample(range(1, 25), ri(1, 6))]
        elif n == 1551:
            yield [ri(1, 300)]
        elif n == 1552:
            yield [r.sample(range(1, 100), size), ri(2, size)]
        elif n == 1553:
            yield [ri(1, 500)]
        elif n == 1556:
            yield [ri(0, 2**31 - 1)]
        elif n == 1557:
            order = r.sample(range(size), size)
            yield [
                size,
                [list(e) for e in combinations(order, 2) if ri(1, 4) == 1]
                or [order[:2]],
            ]
        elif n == 1558:
            yield [nums(size, 0, 10000)]
        elif n == 1559:
            yield [[*map(list, [word(h, "ab") for i in range(m)])]]
        elif n == 1560:
            path = [1]
            for i in range(ri(1, 10)):
                path.append(r.choice([x for x in range(1, size + 1) if x != path[-1]]))
            yield [size, path]
        elif n == 1561:
            yield [nums(3 * ri(1, 2))]
        elif n == 1562:
            yield [r.sample(range(1, size + 1), size), ri(1, size)]
        elif n == 1563:
            yield [a]
        elif n == 1566:
            yield [nums(size, 1, 2), ri(1, 4), ri(2, 4)]
        elif n == 1567:
            yield [nums(size, -3, 3)]
        elif n == 1569:
            z = ri(1, 7)
            yield [r.sample(range(1, z + 1), z)]
        elif n == 1572:
            yield [[nums(m) for i in range(m)]]
        elif n == 1575:
            yield [
                r.sample(range(1, 19), size),
                ri(0, size - 1),
                ri(0, size - 1),
                ri(1, 17),
            ]
        elif n == 1576:
            s = "?"
            for i in range(size):
                s += r.choice([c for c in "abc??" if c != s[-1] or c == "?"])
            yield [s]
        elif n == 1577:
            yield [a, nums(size)]
        elif n == 1578:
            yield [word(size), a]
        elif n == 1579:
            z = ri(2, 5)
            choices = [
                [t, x, y]
                for t in (1, 2, 3)
                for x, y in combinations(range(1, z + 1), 2)
            ]
            yield [z, r.sample(choices, ri(1, min(len(choices), 9)))]
        elif n == 1583:
            z = m * 2
            perm = r.sample(range(z), z)
            yield [
                z,
                [r.sample([x for x in range(z) if x != i], z - 1) for i in range(z)],
                [list(p) for p in zip(perm[::2], perm[1::2])],
            ]
        elif n == 1584:
            yield [
                [
                    list(p)
                    for p in r.sample(list(product(range(-10, 11), repeat=2)), size)
                ]
            ]
        elif n == 1585:
            s = word(ri(1, 7), "0123")
            yield [
                s,
                "".join(r.sample(s, len(s))) if ri(0, 2) else word(len(s), "0123"),
            ]
        elif n == 1589:
            yield [a[:m], [sorted(nums(2, 0, min(m, size) - 1)) for i in range(h)]]
        elif n == 1590:
            yield [a, ri(1, 13)]
        elif n == 1591:
            yield [[nums(h, 1, 4) for _ in range(m)]]
        elif n == 1592:
            yield [
                " " * ri(0, 3)
                + (" " * ri(1, 3)).join(word(ri(1, 6)) for v in range(m))
                + " " * ri(0, 3)
            ]
        elif n == 1594:
            yield [[nums(h, -4, 4) for _ in range(m)]]
        elif n == 1595:
            yield [[nums(min(m, h), 0, 20) for _ in range(max(m, h))]]
        elif n == 1598:
            yield [r.choices(["./", "../", "a/", "hello/", "../"], k=size)]
        elif n == 1599:
            yield [nums(size, 0, 28), ri(1, 9), ri(1, 24)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1502,
        1503,
        1504,
        1505,
        1507,
        1508,
        1509,
        1510,
        1512,
        1513,
        1514,
        1515,
        1518,
        1519,
        1521,
        1523,
        1524,
        1525,
        1526,
        1528,
        1529,
        1530,
        1531,
        1534,
        1535,
        1536,
        1537,
        1539,
        1541,
        1542,
        1544,
        1545,
        1546,
        1547,
        1550,
        1551,
        1552,
        1553,
        1556,
        1557,
        1558,
        1559,
        1560,
        1561,
        1562,
        1563,
        1566,
        1567,
        1568,
        1569,
        1572,
        1573,
        1575,
        1576,
        1577,
        1578,
        1579,
        1582,
        1583,
        1584,
        1585,
        1588,
        1589,
        1590,
        1591,
        1592,
        1593,
        1594,
        1595,
        1598,
        1599,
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
