"""Check CN examples and independent oracles for 1301 to 1400."""

import sys, unittest, random, math, heapq, string
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode, ListNode, linked
from test_lcr_a import random_bst
from test_core import serialize

BATCH = Batch("fourteenth", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from test_tenth import segments
from operator import xor
from functools import reduce


def design(t, n, fn, ops, params):
    obj = fn(*deepcopy(params[0]))
    data = []
    at = {}
    history = defaultdict(list)
    output = [None]
    for i, (name, p) in enumerate(zip(ops[1:], params[1:], strict=True), 1):
        want = None
        if n == 1348:
            if name == "recordTweet":
                data.append(p)
            else:
                freq, key, l, r = p
                unit = dict(minute=60, hour=3600, day=86400)[freq]
                want = [0] * ((r - l) // unit + 1)
                for key2, tm in data:
                    if key2 == key and l <= tm <= r:
                        want[(tm - l) // unit] += 1
        elif n == 1352:
            if name == "add":
                data.append(p[0])
            else:
                want = math.prod(data[-p[0] :])
        elif n == 1357:
            freq, discount, ids, prices = params[0]
            want = sum(k * prices[ids.index(x)] for x, k in zip(*p))
            if i % freq == 0:
                want -= want * discount / 100
        elif n == 1381:
            if name == "push":
                if len(data) < params[0][0]:
                    data.append(p[0])
            elif name == "pop":
                want = data.pop() if data else -1
            else:
                for j in range(min(len(data), p[0])):
                    data[j] += p[1]
        elif n == 1396:
            if name == "checkIn":
                at[p[0]] = p[1:]
            elif name == "checkOut":
                begin, tm = at.pop(p[0])
                history[begin, p[1]].append(p[2] - tm)
            else:
                h = history[tuple(p)]
                want = sum(h) / len(h)
        got = getattr(obj, name)(*deepcopy(p))
        if n in (1357, 1396) and want is not None:
            t.assertAlmostEqual(got, want, places=6)
        else:
            t.assertEqual(got, want, (i, name, p))
        output.append(got)
    return output


def alphametic(words, answer):
    chars = sorted(set("".join(words) + answer))
    leading = {w[0] for w in words + [answer] if len(w) > 1}
    weights = Counter()
    for w in words:
        for i, c in enumerate(w[::-1]):
            weights[c] += 10**i
    for i, c in enumerate(answer[::-1]):
        weights[c] -= 10**i
    for row in permutations(range(10), len(chars)):
        if 0 in row and chars[row.index(0)] in leading:
            continue
        if not sum(weights[c] * v for c, v in zip(chars, row)):
            return True
    return False


def tap(n, ranges):
    cells = [set(range(max(0, i - x), min(n, i + x))) for i, x in enumerate(ranges)]
    return next(
        (len(group) for group in subsets(cells) if len(set().union(*group)) == n), -1
    )


def jumps(a, d):
    @lru_cache(None)
    def solve(i):
        best = 1
        for offset in (-1, 1):
            for step in range(1, d + 1):
                j = i + offset * step
                if not 0 <= j < len(a) or a[j] >= a[i]:
                    break
                best = max(best, 1 + solve(j))
        return best

    return max(map(solve, range(len(a))))


def schedule(events):
    @lru_cache(None)
    def solve(i, days):
        if i == len(events):
            return 0
        l, r = events[i]
        return max(
            [solve(i + 1, days)]
            + [1 + solve(i + 1, days | {x}) for x in range(l, r + 1) if x not in days]
        )

    return solve(0, frozenset())


def make_target(a):
    start = (1,) * len(a)
    todo = [start]
    seen = {start}
    for vector in todo:
        if list(vector) == a:
            return True
        target = sum(vector)
        for i, x in enumerate(a):
            if target <= x:
                row = vector[:i] + (target,) + vector[i + 1 :]
                if row not in seen:
                    todo.append(row)
                    seen.add(row)
    return False


def digitsum(a):
    y, m, d = map(int, a.split("-"))
    leap = lambda n: n % 4 == 0 and (n % 100 != 0 or n % 400 == 0)
    return (
        sum(365 + leap(i) for i in range(1971, y))
        + sum([31, 28 + leap(y), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][: m - 1])
        + d
    )


def probability(n, edges, steps, target):
    current = {(1, frozenset([1])): Fraction(1)}
    for _ in range(steps):
        new = defaultdict(Fraction)
        for (u, seen), p in current.items():
            options = [
                a + b - u for a, b in edges if u in (a, b) and a + b - u not in seen
            ] or [u]
            for v in options:
                new[v, seen | {v}] += p / len(options)
        current = new
    return float(sum(p for (u, seen), p in current.items() if u == target))


def pizza(row):
    if not row:
        return 0
    return max(x + pizza((row[i:] + row[:i])[2:-1]) for i, x in enumerate(row))


def good(lo, hi, banned):
    count = 0
    pos = 0
    while pos < len(lo) and lo[pos] == hi[pos]:
        pos += 1
    if banned in lo[:pos]:
        return 0
    for s in product(string.ascii_lowercase, repeat=len(lo) - pos):
        val = lo[:pos] + "".join(s)
        if lo <= val <= hi and banned not in val:
            count += 1
    return count


def tree_check(n, fn, args):
    root = tree(args[0])
    allnodes = nodes(root)
    if n == 1302:
        depth = {root: 0}
        for p in allnodes:
            for c in (p.left, p.right):
                if c:
                    depth[c] = depth[p] + 1
        deepest = max(depth.values())
        ref = sum(x.val for x, d in depth.items() if d == deepest)
    elif n == 1315:
        parent = {z: p for p in allnodes for z in (p.left, p.right) if z}
        ref = sum(
            z.val for z, p in parent.items() if p in parent and parent[p].val % 2 == 0
        )
    elif n == 1325:
        work = deepcopy(root)
        while work:
            remove = {
                p
                for p in nodes(work)
                if not p.left and not p.right and p.val == args[1]
            }
            if not remove:
                break
            if work in remove:
                work = None
                break
            for p in nodes(work):
                if p.left in remove:
                    p.left = None
                if p.right in remove:
                    p.right = None
        return serialize(fn(root, args[1])), serialize(work)
    elif n == 1339:
        s = sum(v.val for v in allnodes)
        ref = (
            max(
                k * (s - k)
                for k in [sum(v.val for v in nodes(p)) for p in allnodes[1:]]
            )
            % 1000000007
        )
    elif n == 1372:
        ref = 0
        for node, dir in product(allnodes, (0, 1)):
            size = -1
            while node:
                size += 1
                node = node.left if dir == 0 else node.right
                dir ^= 1
            ref = max(ref, size)
    elif n == 1373:
        ref = 0
        for p in allnodes:
            values = [v.val for v in nodes(p, "in")]
            if values == sorted(set(values)):
                ref = max(ref, sum(values))
    else:
        raise AssertionError(n)
    return fn(root), ref


def check(t, n, fn, args, expected, public):
    a, *rest = args
    b, c, d = (rest + [None] * 3)[:3]
    if n in {1348, 1352, 1357, 1381, 1396}:
        got = design(t, n, fn, a, b)
        if expected is not None:
            t.assertEqual(len(got), len(expected))
            for x, y in zip(got, expected):
                if isinstance(y, float):
                    t.assertAlmostEqual(x, y, places=5)
                else:
                    t.assertEqual(x, y)
        return
    if n in {1302, 1315, 1325, 1339, 1372, 1373}:
        got, ref = tree_check(n, fn, args)
    elif n == 1305:
        got = fn(tree(a), tree(b))
        ref = sorted(x for x in a + b if x != None)
    elif n == 1367:
        root = tree(b)

        def match(i, p):
            if i == len(a):
                return True
            return bool(
                p and p.val == a[i] and (match(i + 1, p.left) or match(i + 1, p.right))
            )

        ref = any(match(0, p) for p in nodes(root))
        got = fn(linked(a)[0], root)
    else:
        got = fn(*deepcopy(args))
        if n == 1306:
            valid = {i for i, x in enumerate(a) if x == 0}
            for _ in a:
                valid.update(
                    i for i, x in enumerate(a) if i + x in valid or i - x in valid
                )
            ref = b in valid
        elif n == 1307:
            ref = expected if public and expected is not None else alphametic(a, b)
        elif n == 1309:
            ref = ""
            i = 0
            while i < len(a):
                size = 3 if a[i + 2 : i + 3] == "#" else 1
                ref += string.ascii_lowercase[int(a[i : i + size].strip("#")) - 1]
                i += size
        elif n == 1310:
            ref = [reduce(xor, a[l : r + 1]) for l, r in b]
        elif n == 1311:
            dist = [999] * len(a)
            dist[c] = 0
            for _ in a:
                for i, row in enumerate(b):
                    for j in row:
                        dist[j] = min(dist[j], dist[i] + 1)
            names = [v for i, row in enumerate(a) if dist[i] == d for v in row]
            ref = sorted(set(names), key=lambda x: (names.count(x), x))
        elif n == 1312:

            @lru_cache(None)
            def cost(s):
                if len(s) <= 1:
                    return 0
                return (
                    cost(s[1:-1])
                    if s[0] == s[-1]
                    else 1 + min(cost(s[1:]), cost(s[:-1]))
                )

            ref = cost(a)
        elif n == 1313:
            ref = [x for f, x in zip(a[::2], a[1::2]) for _ in range(f)]
        elif n == 1314:
            ref = [
                [
                    sum(
                        x
                        for u, r in enumerate(a)
                        for v, x in enumerate(r)
                        if abs(u - i) <= b and abs(v - j) <= b
                    )
                    for j in range(len(a[0]))
                ]
                for i in range(len(a))
            ]
        elif n == 1316:
            ref = len(
                {
                    x
                    for x in segments(a)
                    if len(x) % 2 == 0 and x[: len(x) // 2] == x[len(x) // 2 :]
                }
            )
        elif n == 1318:
            ref = sum(
                min(
                    (u != (a >> i & 1)) + (v != (b >> i & 1))
                    for u, v in product(range(2), repeat=2)
                    if u | v == c >> i & 1
                )
                for i in range(31)
            )
        elif n == 1319:
            labels = list(range(a))
            for i, j in b:
                labels = [labels[i] if k == labels[j] else k for k in labels]
            ref = -1 if len(b) < a - 1 else len(set(labels)) - 1
        elif n == 1320:

            def way(row):
                xy = [divmod(ord(x) - 65, 6) for x in row]
                return sum(
                    abs(i - u) + abs(j - v) for (i, j), (u, v) in zip(xy, xy[1:])
                )

            ref = min(
                sum(way([x for x, f in zip(a, mask) if f == j]) for j in (0, 1))
                for mask in product((0, 1), repeat=len(a))
            )
        elif n == 1324:
            ref = [
                "".join(x[i] if i < len(x) else " " for x in a.split()).rstrip()
                for i in range(max(map(len, a.split())))
            ]
        elif n == 1326:
            ref = tap(a, b)
        elif n == 1328:
            ref = min(
                (
                    p
                    for i in range(len(a))
                    for x in string.ascii_lowercase
                    if (p := a[:i] + x + a[i + 1 :]) != p[::-1]
                ),
                default="",
            )
        elif n == 1329:
            ref = deepcopy(a)
            for i, row in enumerate(a):
                for j, x in enumerate(row):
                    ref[i][j] = sorted(
                        v
                        for u, rr in enumerate(a)
                        for z, v in enumerate(rr)
                        if u - z == i - j
                    )[min(i, j)]
        elif n == 1330:

            def score(x):
                return sum(abs(c - d) for c, d in zip(x, x[1:]))

            ref = max(
                score(a[:i] + a[i:j][::-1] + a[j:])
                for i, j in combinations(range(len(a) + 1), 2)
            )
        elif n == 1331:
            ref = [1 + len({v for v in a if v < x}) for x in a]
        elif n == 1332:
            ref = 1 if a == a[::-1] else 2
        elif n == 1333:
            ref = [
                r[0]
                for r in sorted(a, key=lambda r: (-r[1], -r[0]))
                if (not b or r[2]) and r[3] <= c and r[4] <= d
            ]
        elif n == 1334:
            dist = [[0 if x == y else math.inf for y in range(a)] for x in range(a)]
            for x, y, w in b:
                dist[x][y] = dist[y][x] = w
            for k, x, y in product(range(a), repeat=3):
                dist[x][y] = min(dist[x][y], dist[x][k] + dist[k][y])
            ref = min(range(a), key=lambda i: (sum(x <= c for x in dist[i]), -i))
        elif n == 1335:
            ref = min(
                (
                    sum(max(a[l:r]) for l, r in zip((0,) + cuts, cuts + (len(a),)))
                    for cuts in combinations(range(1, len(a)), b - 1)
                ),
                default=-1,
            )
        elif n == 1337:
            ref = sorted(range(len(a)), key=lambda i: sum(a[i]))[:b]
        elif n == 1338:
            ref = next(
                len(x)
                for x in subsets(set(a))
                if sum(v not in x for v in a) * 2 <= len(a)
            )
        elif n == 1340:
            ref = jumps(a, b)
        elif n == 1342:
            ref = 0
            while a:
                a = a - 1 if a % 2 else a // 2
                ref += 1
        elif n == 1343:
            ref = sum(sum(a[i : i + b]) / b >= c for i in range(len(a) - b + 1))
        elif n == 1345:
            dist = {0: 0}
            q = [0]
            for i in q:
                for j, x in enumerate(a):
                    if (x == a[i] or abs(j - i) == 1) and j not in dist:
                        dist[j] = dist[i] + 1
                        q.append(j)
            ref = dist[len(a) - 1]
        elif n == 1346:
            ref = any(x == 2 * y for x, y in permutations(a, 2))
        elif n == 1347:
            ref = sum(max(0, a.count(x) - b.count(x)) for x in set(a))
        elif n == 1351:
            ref = sum(x < 0 for row in a for x in row)
        elif n == 1353:
            ref = schedule(a)
        elif n == 1354:
            ref = make_target(a)
        elif n == 1356:
            ref = sorted(sorted(a), key=lambda x: bin(x).count("1"))
        elif n == 1358:
            ref = sum(len(set(s)) == 3 for s in segments(a))
        elif n == 1359:
            ref = math.factorial(a * 2) // (2**a) % 1000000007
        elif n == 1360:
            ref = abs(digitsum(a) - digitsum(b))
        elif n == 1361:

            def valid(start):
                seen = set()
                q = [start]
                for i in q:
                    if i in seen:
                        return False
                    seen.add(i)
                    q.extend(j for j in (b[i], c[i]) if j != -1)
                return len(seen) == a

            ref = sum(map(valid, range(a))) == 1
        elif n == 1363:
            x = max(
                (
                    int("".join(map(str, sorted(row, reverse=True))))
                    for row in subsets(a)
                    if row and sum(row) % 3 == 0
                ),
                default=-1,
            )
            ref = str(x) if x >= 0 else ""
        elif n == 1365:
            ref = [sum(y < x for y in a) for x in a]
        elif n == 1366:
            rank = sorted(a[0])
            for i in reversed(range(len(rank))):
                rank.sort(key=lambda c: sum(s[i] == c for s in a), reverse=True)
            ref = "".join(rank)
        elif n == 1368:
            q = [(0, 0, 0)]
            done = set()
            while q:
                cost, i, j = heapq.heappop(q)
                if (i, j) in done:
                    continue
                done.add((i, j))
                if i == len(a) - 1 and j == len(a[0]) - 1:
                    ref = cost
                    break
                for (x, y), d0 in zip(DIRS, (3, 4, 1, 2)):
                    u, v = i + x, j + y
                    if 0 <= u < len(a) and 0 <= v < len(a[0]):
                        heapq.heappush(q, (cost + (a[i][j] != d0), u, v))
        elif n == 1370:
            bag = list(a)
            ref = ""
            while bag:
                for direction in (1, -1):
                    while bag:
                        if direction == 1:
                            choice = min(bag)
                        else:
                            choice = max(bag)
                        while True:
                            ref += choice
                            bag.remove(choice)
                            items = [
                                x for x in bag if (ord(x) - ord(choice)) * direction > 0
                            ]
                            if not items:
                                break
                            choice = min(items) if direction == 1 else max(items)
                        break
        elif n == 1371:
            ref = max(
                (
                    len(s)
                    for s in segments(a)
                    if all(s.count(x) % 2 == 0 for x in "aeiou")
                ),
                default=0,
            )
        elif n == 1375:
            ref = sum(
                sorted(a[:i]) == list(range(1, i + 1)) for i in range(1, len(a) + 1)
            )
        elif n == 1376:

            def time(i):
                cost = 0
                while c[i] != -1:
                    i = c[i]
                    cost += d[i]
                return cost

            ref = max(map(time, range(a)))
        elif n == 1377:
            ref = probability(a, b, c, d)
        elif n == 1380:
            ref = [
                x
                for row in a
                for j, x in enumerate(row)
                if min(row) == x == max(r[j] for r in a)
            ]
        elif n == 1383:
            ref = (
                max(
                    sum(b[i] for i in g) * min(c[i] for i in g)
                    for g in subsets(range(a))
                    if 1 <= len(g) <= d
                )
                % 1000000007
            )
        elif n == 1385:
            ref = sum(min(abs(x - y) for y in b) > c for x in a)
        elif n == 1386:
            ref = 0
            for i in range(1, a + 1):
                free = set(range(1, 11)) - {j for r, j in b if r == i}
                groups = [set(range(x, x + 4)) for x in (2, 4, 6)]
                ref += max(
                    len(g)
                    for g in subsets(groups)
                    if len(set().union(*g)) == 4 * len(g) and set().union(*g) <= free
                )
        elif n == 1387:

            def weight(x):
                count = 0
                while x > 1:
                    count += 1
                    x = 3 * x + 1 if x % 2 else x // 2
                return count

            ref = sorted((weight(z), z) for z in range(a, b + 1))[c - 1][1]
        elif n == 1388:
            ref = pizza(a)
        elif n == 1389:
            ref = []
            for i, x in zip(b, a):
                ref.insert(i, x)
        elif n == 1390:
            ref = 0
            for x in a:
                factors = [i for i in range(1, x + 1) if x % i == 0]
                if len(factors) == 4:
                    ref += sum(factors)
        elif n == 1392:
            ref = max((a[:i] for i in range(len(a)) if a.endswith(a[:i])), key=len)
        elif n == 1394:
            ref = max((x for x in a if a.count(x) == x), default=-1)
        elif n == 1395:
            ref = sum(x < y < z or x > y > z for x, y, z in combinations(a, 3))
        elif n == 1397:
            ref = good(b, c, d)
        elif n == 1399:
            sizes = list(
                Counter(sum(map(int, str(i))) for i in range(1, a + 1)).values()
            )
            ref = sizes.count(max(sizes))
        elif n == 1400:
            if public and expected is not None:
                ref = expected
            else:

                @lru_cache(None)
                def possible(letters, k):
                    if len(letters) < k or k == 0:
                        return len(letters) == k
                    for m in range(1, len(letters) - k + 2):
                        for sub in combinations(range(1, len(letters)), m - 1):
                            use = (0,) + sub
                            vals = [letters[j] for j in use]
                            if sum(
                                vals.count(x) % 2 for x in set(vals)
                            ) <= 1 and possible(
                                "".join(
                                    x for j, x in enumerate(letters) if j not in use
                                ),
                                k - 1,
                            ):
                                return True
                    return False

                ref = possible(a, b)
        else:
            raise AssertionError(n)
    if n == 1377:
        t.assertAlmostEqual(got, ref, places=8)
        if expected is not None:
            t.assertAlmostEqual(got, expected, places=5)
    else:
        t.assertEqual(got, ref, args)
        if expected is not None:
            t.assertEqual(got, expected, args)


def operations(n, r):
    ri = r.randint
    types = {
        1348: "TweetCounts",
        1352: "ProductOfNumbers",
        1357: "Cashier",
        1381: "CustomStack",
        1396: "UndergroundSystem",
    }
    ops = [types[n]]
    p = [
        {
            1348: [],
            1352: [],
            1357: [ri(1, 6), ri(0, 100), [1, 7, 9], [ri(1, 300) for _ in range(3)]],
            1381: [ri(1, 10)],
            1396: [],
        }[n]
    ]

    def op(name, *args):
        ops.append(name)
        p.append(list(args))

    cnt = 0
    time = 0
    for _ in range(32):
        if n == 1348:
            key = r.choice("ABC")
            if ri(0, 1):
                op("recordTweet", key, ri(0, 600))
            else:
                op(
                    "getTweetCountsPerFrequency",
                    r.choice(["minute", "hour", "day"]),
                    key,
                    ri(0, 300),
                    ri(300, 600),
                )
        elif n == 1352:
            if not cnt or ri(0, 1):
                op("add", ri(0, 2))
                cnt += 1
            else:
                op("getProduct", ri(1, cnt))
        elif n == 1357:
            products = r.sample([1, 7, 9], ri(1, 3))
            op("getBill", products, [ri(1, 50) for _ in products])
        elif n == 1381:
            code = ri(0, 4)
            if code < 2:
                op("push", ri(1, 30))
            elif code < 4:
                op("pop")
            else:
                op("increment", ri(1, 10), ri(0, 20))
        elif n == 1396:
            a, b = r.sample("ABC", 2)
            i = ri(1, 5)
            time += 1
            op("checkIn", i, a, time)
            time += ri(1, 22)
            op("checkOut", i, b, time)
            op("getAverageTime", a, b)
    return [ops, p]


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def nums(k, lo=1, hi=12):
        return [ri(lo, hi) for _ in range(k)]

    def word(k, letters="abc"):
        return "".join(r.choices(letters, k=k))

    for _ in range(84):
        size = ri(2, 9)
        m, h = ri(2, 6), ri(2, 6)
        a = nums(size)
        if n in {1302, 1315, 1325, 1339, 1372, 1373, 1367}:
            u = TreeNode(ri(1, 5))
            pool = [u]
            for _ in range(size - 1):
                parent = r.choice(pool)
                which = r.choice(
                    [attr for attr in ("left", "right") if not getattr(parent, attr)]
                )
                child = TreeNode(ri(-4 if n == 1373 else 1, 5))
                setattr(parent, which, child)
                if parent.left and parent.right:
                    pool.remove(parent)
                pool.append(child)
            seq = serialize(u)
            if n == 1325:
                yield [seq, ri(1, 5)]
            elif n == 1367:
                yield [nums(ri(1, 4), 1, 5), seq]
            else:
                yield [seq]
        elif n in {1348, 1352, 1357, 1381, 1396}:
            yield operations(n, r)
        elif n == 1305:
            yield [random_bst(r, ri(0, 8)), random_bst(r, ri(0, 8))]
        elif n == 1306:
            yield [nums(size, 0, size - 1), ri(0, size - 1)]
        elif n == 1307:
            yield [
                [word(ri(1, 3), "ABC") for _ in range(ri(2, 4))],
                word(ri(1, 4), "ABCD"),
            ]
        elif n == 1309:
            yield [
                "".join(str(x) + ("#" if x >= 10 else "") for x in nums(size, 1, 26))
            ]
        elif n == 1310:
            yield [a, [sorted([ri(0, size - 1), ri(0, size - 1)]) for _ in a]]
        elif n == 1311:
            friends = [[] for v in a]
            for i, j in combinations(range(size), 2):
                if ri(0, 1):
                    friends[i].append(j)
                    friends[j].append(i)
            yield [
                list(map(list, [r.sample("ABCDEF", ri(1, 4)) for v in a])),
                friends,
                ri(0, size - 1),
                ri(1, size - 1),
            ]
        elif n in {1312, 1316, 1370, 1392}:
            yield [word(ri(1, 25))]
        elif n == 1313:
            yield [nums(size * 2)]
        elif n == 1314:
            yield [[nums(h) for i in range(m)], ri(1, 6)]
        elif n == 1318:
            yield nums(3, 1, 10**9)
        elif n in (1319, 1334):
            e = [[i, j] for i, j in combinations(range(size), 2) if ri(0, 1)] or [
                [0, 1]
            ]
            if n == 1319:
                yield [size, e]
            else:
                yield [size, [edge + [ri(1, 14)] for edge in e], ri(1, 25)]
        elif n == 1320:
            yield [word(ri(2, 9), string.ascii_uppercase)]
        elif n == 1324:
            yield [" ".join(word(ri(1, 8), "ABCD") for _ in a)]
        elif n == 1326:
            yield [size, nums(size + 1, 0, 3)]
        elif n == 1328:
            x = word(ri(0, 8))
            yield [x + (word(1) if not x or ri(0, 1) else "") + x[::-1]]
        elif n == 1329:
            yield [[nums(h) for i in range(m)]]
        elif n in (1330, 1331):
            yield [nums(size, -20, 20)]
        elif n == 1332:
            yield [word(size, "ab")]
        elif n == 1333:
            yield [
                [
                    [i + 1, ri(1, 5), ri(0, 1), ri(1, 20), ri(1, 20)]
                    for i in range(size)
                ],
                ri(0, 1),
                ri(1, 20),
                ri(1, 20),
            ]
        elif n == 1335:
            yield [nums(size, 0, 9), ri(1, min(size + 1, 10))]
        elif n == 1337:
            yield [[sorted(nums(h, 0, 1), reverse=True) for _ in range(m)], ri(1, m)]
        elif n == 1338:
            yield [nums(2 * size, 1, 6)]
        elif n == 1340:
            yield [nums(size, 1, 6), ri(1, size)]
        elif n == 1342:
            yield [ri(0, 10**6)]
        elif n == 1343:
            yield [a, ri(1, size), ri(0, 12)]
        elif n == 1345:
            yield [nums(size * 2, -3, 3)]
        elif n == 1346:
            yield [nums(size, -7, 7)]
        elif n == 1347:
            yield [word(size), word(size)]
        elif n == 1351:
            yield [[[15 - 2 * i - j * 3 for j in range(h)] for i in range(m)]]
        elif n == 1353:
            yield [[sorted(nums(2, 1, 7)) for i in range(size)]]
        elif n == 1354:
            v = [1] * ri(1, 5)
            if ri(0, 1):
                for _ in range(ri(1, 4)):
                    v[r.randrange(len(v))] = sum(v)
            else:
                v = nums(len(v), 1, 10)
            yield [v]
        elif n == 1356:
            yield [nums(size, 0, 10000)]
        elif n == 1358:
            yield [word(ri(3, 24))]
        elif n == 1359:
            yield [ri(1, 500)]
        elif n == 1360:
            yield [
                f"{ri(1971, 2100):04}-{ri(1, 12):02}-{ri(1, 28):02}" for _ in range(2)
            ]
        elif n == 1361:
            left = [-1] * size
            right = left.copy()
            for i in range(1, size):
                (left if i % 2 else right)[(i - 1) // 2] = i
            if ri(0, 1):
                r.choice([left, right])[ri(0, size - 1)] = ri(-1, size - 1)
            yield [size, left, right]
        elif n == 1363:
            yield [nums(size, 0, 9)]
        elif n == 1365:
            yield [nums(size, 0, 15)]
        elif n == 1366:
            yield [
                ["".join(r.sample("ABCDEFGHI"[:size], size)) for i in range(ri(1, 15))]
            ]
        elif n == 1368:
            yield [[nums(h, 1, 4) for i in range(m)]]
        elif n == 1371:
            yield [word(ri(1, 25), "aeioubck")]
        elif n == 1375:
            yield [r.sample(range(1, size + 1), size)]
        elif n == 1376:
            order = r.sample(range(size), size)
            manager = [-1] * size
            for i in range(1, size):
                manager[order[i]] = r.choice(order[:i])
            yield [
                size,
                order[0],
                manager,
                [ri(1, 10) if i in manager else 0 for i in range(size)],
            ]
        elif n == 1377:
            yield [
                size,
                [[i, ri(1, i - 1)] for i in range(2, size + 1)],
                ri(1, size + 1),
                ri(1, size),
            ]
        elif n == 1380:
            seq = r.sample(range(1, 1000), m * h)
            yield [[seq[i : i + h] for i in range(0, m * h, h)]]
        elif n == 1383:
            yield [size, a, nums(size), ri(1, size)]
        elif n == 1385:
            yield [nums(size, -20, 20), nums(m, -20, 20), ri(0, 8)]
        elif n == 1386:
            yield [
                size,
                [
                    list(q)
                    for q in r.sample(
                        list(product(range(1, size + 1), range(1, 11))), ri(1, size * 5)
                    )
                ],
            ]
        elif n == 1387:
            lo = ri(1, 900)
            yield [lo, lo + size - 1, ri(1, size)]
        elif n == 1388:
            yield [nums(3 * ri(1, 3))]
        elif n == 1389:
            yield [a, [ri(0, i) for i in range(size)]]
        elif n == 1390:
            yield [nums(size, 1, 400)]
        elif n == 1394:
            yield [nums(size, 1, 6)]
        elif n == 1395:
            yield [r.sample(range(1, 50), size + 1)]
        elif n == 1397:
            k = ri(1, 3)
            x, y = sorted((word(k, "abxyz"), word(k, "abxyz")))
            yield [k, x, y, word(ri(1, 4), "abc")]
        elif n == 1399:
            yield [ri(1, 600)]
        elif n == 1400:
            yield [word(size), ri(1, size + 1)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1302,
        1305,
        1306,
        1307,
        1309,
        1310,
        1311,
        1312,
        1313,
        1314,
        1315,
        1316,
        1318,
        1319,
        1320,
        1324,
        1325,
        1326,
        1328,
        1329,
        1330,
        1331,
        1332,
        1333,
        1334,
        1335,
        1337,
        1338,
        1339,
        1340,
        1342,
        1343,
        1345,
        1346,
        1347,
        1348,
        1351,
        1352,
        1353,
        1354,
        1356,
        1357,
        1358,
        1359,
        1360,
        1361,
        1363,
        1365,
        1366,
        1367,
        1368,
        1370,
        1371,
        1372,
        1373,
        1375,
        1376,
        1377,
        1380,
        1381,
        1383,
        1385,
        1386,
        1387,
        1388,
        1389,
        1390,
        1392,
        1394,
        1395,
        1396,
        1397,
        1399,
        1400,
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
