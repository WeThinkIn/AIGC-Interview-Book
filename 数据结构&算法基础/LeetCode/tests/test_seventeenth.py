"""Check CN examples and independent oracles for 1601 to 1700."""

import sys, unittest, random, math, re, string
from collections import Counter, deque, defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product, accumulate, chain
from pathlib import Path
from functools import lru_cache

from local_batch import Batch
from test_hot100 import tree, TreeNode, ListNode, linked, collect

BATCH = Batch("seventeenth", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from test_tenth import segments


def design(t, n, fn, ops, ps):
    row = []
    out = [None]
    obj = fn(*deepcopy(ps[0]))
    if n == 1603:
        row = ps[0].copy()
    if n == 1656:
        stream = {}
        ptr = 1
    for cmd, p in zip(ops[1:], ps[1:], strict=True):
        got = getattr(obj, cmd)(*p)
        want = None
        if n == 1603:
            i = p[0] - 1
            want = row[i] > 0
            if want:
                row[i] -= 1
        if n == 1622:
            x = p[0]
            if cmd == "append":
                row.append(x)
            elif cmd == "addAll":
                row = [(v + x) % 1000000007 for v in row]
            elif cmd == "multAll":
                row = [v * x % 1000000007 for v in row]
            else:
                want = row[x] if x < len(row) else -1
        if n == 1656:
            stream[p[0]] = p[1]
            want = []
            while ptr in stream:
                want.append(stream.pop(ptr))
                ptr += 1
        if n == 1670:
            if cmd.startswith("push"):
                row.insert(
                    {"pushFront": 0, "pushMiddle": len(row) // 2, "pushBack": len(row)}[
                        cmd
                    ],
                    p[0],
                )
            else:
                want = (
                    row.pop(
                        {
                            "popFront": 0,
                            "popMiddle": (len(row) - 1) // 2,
                            "popBack": -1,
                        }[cmd]
                    )
                    if row
                    else -1
                )
        t.assertEqual(got, want, (cmd, p))
        out.append(got)
    return out


def diameters(n, edges):
    graph = [set() for _ in range(n)]
    for a, b in edges:
        graph[a - 1].add(b - 1)
        graph[b - 1].add(a - 1)
    ans = [0] * (n - 1)
    for sub in subsets(range(n)):
        if len(sub) < 2:
            continue
        best = 0
        for src in sub:
            q = [src]
            dist = {src: 0}
            for i in q:
                for j in graph[i].intersection(sub):
                    if j not in dist:
                        dist[j] = dist[i] + 1
                        q.append(j)
            if len(dist) != len(sub):
                break
            best = max(best, max(dist.values()))
        else:
            ans[best - 1] += 1
    return ans


def rank_matrix(a):
    m, n = len(a), len(a[0])
    out = [[1] * n for _ in a]
    for loop in range(m * n + 1):
        old = deepcopy(out)
        for i, j in product(range(m), range(n)):
            near = [(k, j) for k in range(m)] + [(i, k) for k in range(n)]
            out[i][j] = max(
                old[x][y] + int(a[x][y] < a[i][j])
                for x, y in near
                if a[x][y] <= a[i][j]
            )
        if out == old:
            return out
    raise AssertionError("inconsistent")


def reachable(n, edges, u, v, limit=math.inf):
    seen = {u}
    for _ in range(n):
        for a, b, w in edges:
            if w < limit and (a in seen or b in seen):
                seen.update([a, b])
    return v in seen


def transform(s, a, b):
    todo = [s]
    seen = {s}
    for word in todo:
        rotated = word[-b:] + word[:-b]
        shifted = "".join(
            c if i % 2 == 0 else str((int(c) + a) % 10) for i, c in enumerate(word)
        )
        for x in rotated, shifted:
            if x not in seen:
                seen.add(x)
                todo.append(x)
    return min(seen)


def stairs(forbidden, a, b, x):
    seen = set()
    todo = [(0, True, 0)]
    for i, can_back, dist in todo:
        if i == x:
            return dist
        if i in forbidden or not 0 <= i < 250 or (i, can_back) in seen:
            continue
        seen.add((i, can_back))
        todo.append((i + a, True, dist + 1))
        if can_back:
            todo.append((i - b, False, dist + 1))
    return -1


def happiness(m, n, a, b):
    best = 0
    for row in product((0, 1, 2), repeat=m * n):
        if row.count(1) > a or row.count(2) > b:
            continue
        total = 0
        for i, v in enumerate(row):
            if v:
                x, y = divmod(i, n)
                near = sum(
                    row[u * n + w] > 0
                    for u, w in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
                    if 0 <= u < m and 0 <= w < n
                )
                total += 120 - near * 30 if v == 1 else 40 + near * 20
        best = max(best, total)
    return best


def compatible(a, k):
    m = len(a) // k

    @lru_cache(None)
    def solve(ids):
        if not ids:
            return 0
        best = math.inf
        for other in combinations(ids[1:], m - 1):
            idx = (ids[0],) + other
            values = {a[j] for j in idx}
            if len(values) == m:
                best = min(
                    best,
                    max(values)
                    - min(values)
                    + solve(tuple(j for j in ids if j not in idx)),
                )
        return best

    x = solve(tuple(range(len(a))))
    return -1 if x == math.inf else x


def packages(a, k, weight):
    @lru_cache(None)
    def solve(i):
        if i == len(a):
            return 0
        best = math.inf
        for j in range(i + 1, min(len(a), i + k) + 1):
            if sum(v for x, v in a[i:j]) <= weight:
                route = [0] + [x for x, v in a[i:j]] + [0]
                best = min(
                    best, solve(j) + sum(x != y for x, y in zip(route, route[1:]))
                )
        return best

    return solve(0)


def boxes(a):
    @lru_cache(None)
    def dp(left, base):
        best = 0
        for i in left:
            for vals in set(permutations(a[i])):
                if all(v <= b for v, b in zip(vals, base)):
                    best = max(best, vals[2] + dp(left - {i}, vals))
        return best

    return dp(frozenset(range(len(a))), (math.inf,) * 3)


def check(t, n, fn, args, expected, public):
    a, *rest = args
    b, c, d = (rest + [None] * 3)[:3]
    if n in (1603, 1622, 1656, 1670):
        got = design(t, n, fn, a, b)
        if expected is not None:
            t.assertEqual(got, expected)
        return
    if n == 1669:
        head, nodes1 = linked(a)
        head2, nodes2 = linked(d)
        result = collect(fn(head, b, c, head2))
        t.assertEqual(result, nodes1[:b] + nodes2 + nodes1[c + 1 :])
        got = [p.val for p in result]
    elif n == 1609:
        got = fn(tree(a))
    else:
        got = fn(*deepcopy(args))
    if n == 1601:
        ref = max(
            len(row)
            for row in subsets(b)
            if Counter(x for x, y in row) == Counter(y for x, y in row)
        )
    elif n == 1604:
        groups = defaultdict(list)
        for name, tm in zip(a, b):
            h, m = map(int, tm.split(":"))
            groups[name].append(h * 60 + m)
        ref = sorted(
            x
            for x, l in groups.items()
            if any(max(g) - min(g) <= 60 for g in combinations(l, 3))
        )
    elif n == 1608:
        ref = next((i for i in range(len(a) + 1) if sum(v >= i for v in a) == i), -1)
    elif n == 1609:
        rows = defaultdict(list)

        def collect_level(x, h):
            if x:
                rows[h].append(x.val)
                collect_level(x.left, h + 1)
                collect_level(x.right, h + 1)

        collect_level(tree(a), 0)
        ref = all(
            row == sorted(set(row), reverse=bool(k % 2))
            and all((x + k) % 2 for x in row)
            for k, row in rows.items()
        )
    elif n == 1610:
        angles = [
            math.degrees(math.atan2(y - c[1], x - c[0])) % 360
            for x, y in a
            if [x, y] != c
        ]
        ref = (
            len(a)
            - len(angles)
            + max(
                (sum((j - i) % 360 <= b + 1e-8 for j in angles) for i in angles),
                default=0,
            )
        )
    elif n == 1611:
        todo = [(a, 0)]
        seen = set()
        for x, cost in todo:
            if not x:
                ref = cost
                break
            if x in seen or x >= 2048:
                continue
            seen.add(x)
            for bit in range(11):
                if not bit or x % (1 << bit) == 1 << (bit - 1):
                    todo.append((x ^ (1 << bit), cost + 1))
    elif n == 1614:
        x = a
        ref = 0
        while "(" in x:
            x = re.sub(r"\([^()]*\)", "", x)
            ref += 1
    elif n == 1615:
        ref = max(
            sum(x in g or y in g for x, y in b) for g in combinations(range(a), 2)
        )
    elif n == 1616:
        ref = any(
            row == row[::-1]
            for i in range(len(a) + 1)
            for row in (a[:i] + b[i:], b[:i] + a[i:])
        )
    elif n == 1617:
        ref = diameters(a, b)
    elif n == 1619:
        row = a.copy()
        for _ in range(len(a) // 20):
            row.remove(min(row))
            row.remove(max(row))
        ref = sum(row) / len(row)
    elif n == 1620:

        def score(p):
            return sum(
                int(q / (1 + math.dist(p, (x, y))))
                for x, y, q in a
                if math.dist(p, (x, y)) <= b
            )

        ref = list(
            max(
                product(
                    range(max(x for x, y, q in a) + 1),
                    range(max(y for x, y, q in a) + 1),
                ),
                key=score,
            )
        )
    elif n == 1621:

        @lru_cache(None)
        def ways(i, left):
            if not left:
                return 1
            return sum(ways(y, left - 1) for x, y in combinations(range(i, a), 2))

        ref = ways(0, b) % 1000000007
    elif n == 1624:
        ref = max(
            (j - i - 1 for i, j in combinations(range(len(a)), 2) if a[i] == a[j]),
            default=-1,
        )
    elif n == 1625:
        ref = transform(a, b, c)
    elif n == 1626:
        ref = max(
            sum(a[i] for i in row)
            for row in subsets(range(len(a)))
            if all((b[x] - b[y]) * (a[x] - a[y]) >= 0 for x, y in combinations(row, 2))
        )
    elif n == 1627:
        edges = [
            (i, j, 1) for i, j in combinations(range(1, a + 1), 2) if math.gcd(i, j) > b
        ]
        ref = [reachable(a, edges, i, j) for i, j in c]
    elif n == 1629:
        ref = max((x - y, z) for x, y, z in zip(a, [0] + a, b))[1]
    elif n == 1630:
        ref = []
        for i, j in zip(b, c):
            row = sorted(a[i : j + 1])
            ref.append(len({x - y for x, y in zip(row, row[1:])}) == 1)
    elif n == 1631:
        m, h = len(a), len(a[0])
        edges = [
            (x * h + y, u * h + v, abs(a[x][y] - a[u][v]))
            for x, y in product(range(m), range(h))
            for u, v in ((x + 1, y), (x, y + 1))
            if u < m and v < h
        ]
        ref = next(
            d
            for d in sorted({0} | {w for x, y, w in edges})
            if reachable(m * h, edges, 0, m * h - 1, d + 1)
        )
    elif n == 1632:
        ref = rank_matrix(a)
    elif n == 1636:
        ref = sorted(sorted(a, reverse=True), key=a.count)
    elif n == 1637:
        xs = {x for x, y in a}
        ref = max(
            (
                j - i
                for i, j in combinations(sorted(xs), 2)
                if not any(i < x < j for x in xs)
            ),
            default=0,
        )
    elif n == 1638:
        ref = sum(
            len(x) == len(y) and sum(i != j for i, j in zip(x, y)) == 1
            for x in segments(a)
            for y in segments(b)
        )
    elif n == 1639:
        ref = sum(
            math.prod(sum(row[i] == ch for row in a) for i, ch in zip(ids, b))
            for ids in combinations(range(len(a[0])), len(b))
        )
    elif n == 1640:
        ref = any(list(chain.from_iterable(row)) == a for row in permutations(b))
    elif n == 1641:
        cnt = [1] * 5
        for _ in range(1, a):
            cnt = [sum(cnt[: i + 1]) for i in range(5)]
        ref = sum(cnt)
    elif n == 1642:

        @lru_cache(None)
        def go(i, brick, stairs):
            if i == len(a) - 1:
                return i
            diff = max(0, a[i + 1] - a[i])
            return max(
                go(i + 1, brick - diff, stairs) if brick >= diff else i,
                go(i + 1, brick, stairs - 1) if stairs else i,
            )

        ref = go(0, b, c)
    elif n == 1643:
        ref = sorted(
            "".join("H" if i in positions else "V" for i in range(sum(a)))
            for positions in combinations(range(sum(a)), a[1])
        )[b - 1]
    elif n == 1646:

        def v(i):
            return i if i < 2 else v(i // 2) + (v(i // 2 + 1) if i % 2 else 0)

        ref = max(map(v, range(a + 1)))
    elif n == 1647:
        cnt = Counter(a).values()
        ref = len(a) - max(
            sum(row)
            for row in product(*(range(x + 1) for x in cnt))
            if sum(x > 0 for x in row) == len(set(row) - {0})
        )
    elif n == 1648:
        ref = (
            sum(sorted([y for x in a for y in range(1, x + 1)], reverse=True)[:b])
            % 1000000007
        )
    elif n == 1649:
        ref = sum(
            min(sum(y < x for y in a[:i]), sum(y > x for y in a[:i]))
            for i, x in enumerate(a)
        )
    elif n == 1652:
        ref = [
            sum(
                a[(i + j * (1 if b > 0 else -1)) % len(a)] for j in range(1, abs(b) + 1)
            )
            for i in range(len(a))
        ]
    elif n == 1653:
        ref = min(a[:i].count("b") + a[i:].count("a") for i in range(len(a) + 1))
    elif n == 1654:
        ref = stairs(a, b, c, d)
    elif n == 1655:
        cnt = Counter(a)
        ref = any(
            all(sum(v for i, v in zip(row, b) if i == x) <= cnt[x] for x in cnt)
            for row in product(cnt, repeat=len(b))
        )
    elif n == 1657:
        ref = set(a) == set(b) and sorted(a.count(x) for x in set(a)) == sorted(
            b.count(x) for x in set(b)
        )
    elif n == 1658:
        ref = min(
            (
                i + len(a) - j
                for i in range(len(a) + 1)
                for j in range(i, len(a) + 1)
                if sum(a[:i]) + sum(a[j:]) == b
            ),
            default=-1,
        )
    elif n == 1659:
        ref = happiness(a, b, c, d)
    elif n == 1662:
        ref = "".join(a) == "".join(b)
    elif n == 1663:
        ref = ""
        for i in range(a):
            x = next(v for v in range(1, 27) if a - i - 1 <= b - v <= 26 * (a - i - 1))
            ref += chr(x + 96)
            b -= x
    elif n == 1664:
        ref = 0
        for i in range(len(a)):
            row = a[:i] + a[i + 1 :]
            ref += sum(row[::2]) == sum(row[1::2])
    elif n == 1665:

        def energy(row):
            spent = best = 0
            for x, y in row:
                best = max(best, y + spent)
                spent += x
            return best

        ref = min(energy(row) for row in permutations(a))
    elif n == 1668:
        ref = max(i for i in range(len(a) + 1) if b * i in a)
    elif n == 1669:
        ref = a[:b] + d + a[c + 1 :]
    elif n == 1671:

        def mountain(row):
            return any(
                all(x < y for x, y in zip(row[:i], row[1 : i + 1]))
                and all(x > y for x, y in zip(row[i:], row[i + 1 :]))
                for i in range(1, len(row) - 1)
            )

        ref = len(a) - max(len(row) for row in subsets(a) if mountain(row))
    elif n == 1672:
        ref = max(sum(row) for row in a)
    elif n == 1673:
        ref = list(min(combinations(a, b)))
    elif n == 1674:

        def cost(x, y, s):
            return 0 if x + y == s else 1 if any(1 <= s - z <= b for z in [x, y]) else 2

        ref = min(
            sum(cost(a[i], a[-1 - i], v) for i in range(len(a) // 2))
            for v in range(2, b * 2 + 1)
        )
    elif n == 1675:

        def options(x):
            row = set()
            while x % 2 == 0:
                row.add(x)
                x //= 2
            return row | {x, 2 * x}

        ref = min(max(row) - min(row) for row in product(*map(options, a)))
    elif n == 1678:
        ref = "".join(
            {"G": "G", "()": "o", "(al)": "al"}[x]
            for x in re.findall(r"G|\(\)|\(al\)", a)
        )
    elif n == 1679:

        @lru_cache(None)
        def pairs(row):
            if len(row) < 2:
                return 0
            return max(
                [pairs(row[1:])]
                + [
                    1 + pairs(row[1:i] + row[i + 1 :])
                    for i in range(1, len(row))
                    if row[0] + row[i] == b
                ]
            )

        ref = pairs(tuple(a))
    elif n == 1680:
        ref = int("".join(bin(x)[2:] for x in range(1, a + 1)), 2) % 1000000007
    elif n == 1681:
        ref = compatible(a, b)
    elif n == 1684:
        ref = sum(all(c in a for c in word) for word in b)
    elif n == 1685:
        ref = [sum(abs(x - y) for y in a) for x in a]
    elif n == 1686:

        @lru_cache(None)
        def game(ids, alice):
            if not ids:
                return 0
            vals = [
                game(ids - {i}, not alice) + (a[i] if alice else -b[i]) for i in ids
            ]
            return max(vals) if alice else min(vals)

        diff = game(frozenset(range(len(a))), True)
        ref = (diff > 0) - (diff < 0)
    elif n == 1687:
        ref = packages(a, c, d)
    elif n == 1688:
        ref = 0
        while a > 1:
            ref += a // 2
            a = (a + 1) // 2
    elif n == 1689:
        row = list(map(int, a))
        ref = 0
        while any(row):
            ref += 1
            row = [max(0, x - 1) for x in row]
    elif n == 1690:

        @lru_cache(None)
        def game(row):
            if len(row) == 1:
                return 0
            return max(sum(sub) - game(sub) for sub in (row[1:], row[:-1]))

        ref = game(tuple(a))
    elif n == 1691:
        ref = boxes(a)
    elif n == 1694:
        digits = "".join(x for x in a if x.isdigit())
        lengths = [3] * (len(digits) // 3)
        if len(digits) % 3 == 1:
            lengths[-1:] = [2, 2]
        if len(digits) % 3 == 2:
            lengths.append(2)
        ref = "-".join(digits[i - k : i] for i, k in zip(accumulate(lengths), lengths))
    elif n == 1695:
        ref = max(sum(s) for s in segments(a) if len(set(s)) == len(s))
    elif n == 1696:
        best = [a[0]]
        for x in a[1:]:
            best.append(x + max(best[-b:]))
        ref = best[-1]
    elif n == 1697:
        ref = [reachable(a, b, x, y, w) for x, y, w in c]
    elif n == 1700:
        queue = deque(a)
        for x in b:
            if x not in queue:
                break
            while queue[0] != x:
                queue.rotate(-1)
            queue.popleft()
        ref = len(queue)
    else:
        raise AssertionError(n)
    if n == 1619:
        t.assertAlmostEqual(ref, got, places=7)
        if expected is not None:
            t.assertLessEqual(abs(got - expected), 1e-5)
    else:
        t.assertEqual(got, ref, args)
        if expected is not None:
            t.assertEqual(got, expected, args)


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def nums(k, lo=1, hi=10):
        return [ri(lo, hi) for i in range(k)]

    def word(k, letters="abc"):
        return "".join(r.choices(letters, k=k))

    for _ in range(66):
        size = ri(3, 8)
        m, h = ri(1, 4), ri(1, 4)
        a = nums(size)
        if n == 1601:
            yield [m, [nums(2, 0, m - 1) for _ in a]]
        elif n in (1603, 1622, 1656, 1670):
            ops = [
                {
                    1603: "ParkingSystem",
                    1622: "Fancy",
                    1656: "OrderedStream",
                    1670: "FrontMiddleBackQueue",
                }[n]
            ]
            ps = [{1603: nums(3, 0, 9), 1622: [], 1656: [size], 1670: []}[n]]
            if n == 1656:
                for i in r.sample(range(1, size + 1), size):
                    ops.append("insert")
                    ps.append([i, word(5)])
            else:
                for _ in range(70):
                    if n == 1603:
                        key = "addCar"
                        p = [ri(1, 3)]
                    if n == 1622:
                        key = r.choice(["append", "multAll", "addAll", "getIndex"])
                        p = [ri(0, 17) if key == "getIndex" else ri(1, 100)]
                    if n == 1670:
                        key = r.choice(["pop", "push"]) + r.choice(
                            ["Front", "Back", "Middle"]
                        )
                        p = [ri(1, 100)] if key.startswith("push") else []
                    ops.append(key)
                    ps.append(p)
            yield [ops, ps]
        elif n == 1604:
            rows = r.sample(list(product("abc", range(300))), ri(2, 18))
            yield [[c for c, x in rows], [f"{x // 60:02}:{x % 60:02}" for c, x in rows]]
        elif n == 1608:
            yield [nums(size, 0, 12)]
        elif n == 1609:
            yield [a if ri(0, 1) else [1, 8, 6, 1, 3, 5, 7][:size]]
        elif n == 1610:
            yield [[nums(2, 0, 8) for _ in a], ri(0, 359), nums(2, 0, 8)]
        elif n == 1611:
            yield [ri(0, 600)]
        elif n == 1614:
            v = "1"
            for i in range(size):
                v = "(" + v + ")+1" if ri(0, 1) else v + "+(1)"
            yield [v]
        elif n == 1615:
            yield [size, [list(e) for e in combinations(range(size), 2) if ri(0, 1)]]
        elif n == 1616:
            yield [word(size), word(size)]
        elif n == 1617:
            yield [size, [[i, ri(1, i - 1)] for i in range(2, size + 1)]]
        elif n == 1619:
            yield [nums(20 * m, 0, 1000)]
        elif n == 1620:
            yield [[nums(3, 0, 8) for _ in a], ri(1, 8)]
        elif n == 1621:
            yield [size, ri(1, size - 1)]
        elif n == 1624:
            yield [word(size)]
        elif n == 1625:
            yield [word(2 * m, string.digits), ri(1, 9), ri(1, 2 * m - 1)]
        elif n == 1626:
            yield [a, nums(size, 1, 6)]
        elif n == 1627:
            yield [size, ri(0, size), [r.sample(range(1, size + 1), 2) for _ in a]]
        elif n == 1629:
            yield [list(accumulate(a)), word(size)]
        elif n == 1630:
            l, q = zip(*(sorted(r.sample(range(size), 2)) for _ in a))
            yield [a, list(l), list(q)]
        elif n == 1631:
            yield [[nums(h) for _ in range(m)]]
        elif n == 1632:
            yield [[nums(h, -2, 2) for _ in range(m)]]
        elif n == 1636:
            yield [nums(size, -8, 8)]
        elif n == 1637:
            yield [[nums(2, 0, 20) for _ in a]]
        elif n == 1638:
            yield [word(size), word(size)]
        elif n == 1639:
            yield [[word(size, "ab") for _ in range(m)], word(ri(1, size + 2), "ab")]
        elif n == 1640:
            loc = r.sample(range(1, 25), size)
            cuts = sorted(r.sample(range(1, size), min(m, size - 1)))
            parts = [loc[i:j] for i, j in zip([0] + cuts, cuts + [size])]
            r.shuffle(parts)
            yield [loc if ri(0, 1) else r.sample(loc, size), parts]
        elif n == 1641:
            yield [ri(1, 50)]
        elif n == 1642:
            yield [a, ri(0, 12), ri(0, 3)]
        elif n == 1643:
            yield [[m, h], ri(1, math.comb(m + h, h))]
        elif n == 1646:
            yield [ri(0, 100)]
        elif n == 1647:
            yield [word(ri(1, 12), "abcde")]
        elif n == 1648:
            yield [a, ri(1, sum(a))]
        elif n == 1649:
            yield [a]
        elif n == 1652:
            yield [a, ri(1 - size, size - 1)]
        elif n == 1653:
            yield [word(ri(1, 30), "ab")]
        elif n == 1654:
            x = ri(0, 24)
            yield [
                r.sample([i for i in range(1, 24) if i != x], size),
                ri(1, 11),
                ri(1, 11),
                x,
            ]
        elif n == 1655:
            yield [nums(size + 6, 1, 4), nums(m, 1, 6)]
        elif n == 1657:
            yield [word(size), word(size)]
        elif n == 1658:
            yield [a, ri(1, sum(a) + 1)]
        elif n == 1659:
            m = ri(1, 2)
            h = ri(1, 3)
            yield [m, h, ri(0, m * h), ri(0, m * h)]
        elif n == 1662:
            s = word(size)
            yield [[s[:1], s[1:]], [s[:2], s[2:]] if ri(0, 1) else [word(size)]]
        elif n == 1663:
            yield [size, ri(size, size * 26)]
        elif n == 1664:
            yield [a]
        elif n == 1665:
            yield [[[v, v + ri(0, 8)] for v in a[:6]]]
        elif n == 1668:
            yield [word(size * 3, "ab"), word(m, "ab")]
        elif n == 1669:
            yield [a, *sorted(nums(2, 1, size - 2)), nums(m)]
        elif n == 1671:
            yield [[1, 12] + nums(size - 2)]
        elif n == 1672:
            yield [[nums(m) for i in range(h)]]
        elif n == 1673:
            yield [a, ri(1, size)]
        elif n == 1674:
            yield [nums(2 * m, 1, h), h]
        elif n == 1675:
            yield [nums(ri(2, 6), 1, 18)]
        elif n == 1678:
            yield ["".join(r.choices(["G", "()", "(al)"], k=size))]
        elif n == 1679:
            yield [a, ri(1, 20)]
        elif n == 1680:
            yield [ri(1, 300)]
        elif n == 1681:
            z = r.choice([2, 4, 6, 8])
            yield [nums(z, 1, z), r.choice([v for v in range(1, z + 1) if z % v == 0])]
        elif n == 1684:
            yield ["".join(r.sample("abcd", m)), [word(ri(1, 5), "abcd") for v in a]]
        elif n == 1685:
            yield [sorted(a)]
        elif n == 1686:
            yield [a, nums(size)]
        elif n == 1687:
            yield [[[ri(1, m), v] for v in a], m, ri(1, size), ri(max(a), sum(a))]
        elif n == 1688:
            yield [ri(1, 200)]
        elif n == 1689:
            yield [str(ri(1, 99999999))]
        elif n == 1690:
            yield [a]
        elif n == 1691:
            yield [[nums(3, 1, 10) for i in range(m + 1)]]
        elif n == 1694:
            yield [word(2, string.digits) + word(size, "01234 -")]
        elif n == 1695:
            yield [a]
        elif n == 1696:
            yield [nums(size, -10, 10), ri(1, size)]
        elif n == 1697:
            yield [
                size,
                [r.sample(range(size), 2) + [ri(1, 10)] for i in range(2 * size)],
                [r.sample(range(size), 2) + [ri(1, 10)] for _ in a],
            ]
        elif n == 1700:
            yield [nums(size, 0, 1), nums(size, 0, 1)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1601,
        1603,
        1604,
        1608,
        1609,
        1610,
        1611,
        1614,
        1615,
        1616,
        1617,
        1619,
        1620,
        1621,
        1622,
        1624,
        1625,
        1626,
        1627,
        1629,
        1630,
        1631,
        1632,
        1636,
        1637,
        1638,
        1639,
        1640,
        1641,
        1642,
        1643,
        1646,
        1647,
        1648,
        1649,
        1652,
        1653,
        1654,
        1655,
        1656,
        1657,
        1658,
        1659,
        1662,
        1663,
        1664,
        1665,
        1668,
        1669,
        1670,
        1671,
        1672,
        1673,
        1674,
        1675,
        1678,
        1679,
        1680,
        1681,
        1684,
        1685,
        1686,
        1687,
        1688,
        1689,
        1690,
        1691,
        1694,
        1695,
        1696,
        1697,
        1700,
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
