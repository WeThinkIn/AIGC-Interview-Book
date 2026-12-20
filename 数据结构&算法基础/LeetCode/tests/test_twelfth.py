"""Check CN examples and independent oracles for 1101 to 1200."""

import sys, unittest, random, math, re
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations, permutations
from pathlib import Path
from functools import lru_cache

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode, ListNode, linked, collect
from test_lcr_a import random_bst
from test_core import serialize

BATCH = Batch("twelfth", dict(TreeNode=TreeNode, ListNode=ListNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


from test_tenth import segments
from test_eleventh import root_paths
from datetime import date
from calendar import monthrange


def design(t, n, fn, ops, vals):
    obj = fn(*deepcopy(vals[0]))
    rows = []
    if n == 1146:
        now = [0] * vals[0][0]
    result = [None]
    for m, args in zip(ops[1:], vals[1:], strict=True):
        got = getattr(obj, m)(*args)
        val = None
        if n == 1146:
            if m == "snap":
                val = len(rows)
                rows.append(now[:])
            elif m == "get":
                val = rows[args[1]][args[0]]
            else:
                now[args[0]] = args[1]
        elif n == 1157:
            a, b, k = args
            frame = vals[0][0][a : b + 1]
            val = next((x for x, c in Counter(frame).items() if c >= k), -1)
        elif n == 1172:
            if m == "push":
                i = next(
                    (j for j, s in enumerate(rows) if len(s) < vals[0][0]), len(rows)
                )
                if i == len(rows):
                    rows.append([])
                rows[i].append(args[0])
            else:
                i = (
                    args[0]
                    if m == "popAtStack"
                    else next((j for j in range(len(rows) - 1, -1, -1) if rows[j]), -1)
                )
                val = rows[i].pop() if 0 <= i < len(rows) and rows[i] else -1
        t.assertEqual(got, val, (n, m, args))
        result.append(got)
    return result


def base_game(p, x):
    graph = defaultdict(set)
    for node in nodes(p):
        for v in [node.left, node.right]:
            if v:
                graph[node.val].add(v.val)
                graph[v.val].add(node.val)

    def distances(start):
        d = {start: 0}
        q = [start]
        for a in q:
            for b in graph[a]:
                if b not in d:
                    d[b] = d[a] + 1
                    q.append(b)
        return d

    d = distances(x)
    for y in graph:
        if y == x:
            continue
        second = distances(y)
        if 2 * sum(second[v] < d[v] for v in graph) > len(graph):
            return True
    return False


def bool_result(s):
    def merge(m):
        op, raw = m.groups()
        row = [x == "t" for x in raw.split(",")]
        value = {"!": not row[0], "&": all(row), "|": any(row)}[op]
        return "t" if value else "f"

    while "(" in s:
        s = re.sub(r"([!&|])\(([tf,]+)\)", merge, s)
    return s == "t"


def game(a):
    @lru_cache(None)
    def margin(i, m):
        if i == len(a):
            return 0
        return max(
            sum(a[i:j]) - margin(j, max(m, j - i))
            for j in range(i + 1, min(len(a), i + 2 * m) + 1)
        )

    return (sum(a) + margin(0, 1)) // 2


def zigzag(a):
    @lru_cache(None)
    def solve(i, prev, turn):
        if i == len(a):
            return 0
        return min(
            (
                a[i] - x + solve(i + 1, x, -turn)
                for x in range(min(a) - 1, a[i] + 1)
                if (x - prev) * turn > 0
            ),
            default=math.inf,
        )

    return min(solve(0, -math.inf, 1), solve(0, math.inf, -1))


def no_zero(seq):
    @lru_cache(None)
    def choices(xs):
        ans = set()
        for i in range(len(xs)):
            for j in range(i + 1, len(xs) + 1):
                if sum(xs[i:j]) == 0:
                    ans.update(choices(xs[:i] + xs[j:]))
        return ans or {xs}

    return choices(tuple(seq))


def bridge(n, edges):
    for i, e in enumerate(edges):
        others = edges[:i] + edges[i + 1 :]
        connected = {0}
        while True:
            nxt = connected | {
                x for edge in others if set(edge) & connected for x in edge
            }
            if nxt == connected:
                break
            connected = nxt
        if len(connected) < n:
            yield sorted(e)


def build_levels(k):
    q = [1]
    previous = {}
    while k not in q:
        cur = 2 * len(q)
        new = list(range(cur, 2 * cur))
        if (cur.bit_length() % 2) == 0:
            new.reverse()
        for i, j in enumerate(new):
            previous[j] = q[i // 2]
        q = new
    path = [k]
    while path[-1] != 1:
        path.append(previous[path[-1]])
    return path[::-1]


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (1146, 1157, 1172):
        got = want = design(t, n, fn, *args)
    elif n in (1123, 1145, 1161):
        p = tree(a)
        if n == 1123:
            all_paths = list(root_paths(p))
            length = max(map(len, all_paths))
            deepest = [s for s in all_paths if len(s) == length]
            v = next(
                row[0] for row in reversed(list(zip(*deepest))) if len(set(row)) == 1
            )
            value = fn(p)
            t.assertIs(value, v)
            want = got = serialize(v)
        elif n == 1145:
            want = base_game(p, args[-1])
            got = fn(p, *args[1:])
        else:

            def fill(p, d):
                if p:
                    vals[d] += p.val
                    fill(p.left, d + 1)
                    fill(p.right, d + 1)

            vals = defaultdict(int)
            fill(p, 1)
            want = max(vals, key=lambda d: (vals[d], -d))
            got = fn(p)
    elif n == 1171:
        p, _ = linked(a)
        got = [v.val for v in collect(fn(p))]
        valid = no_zero(a)
        t.assertIn(tuple(got), valid)
        if expected is not None:
            t.assertIn(tuple(expected), valid)
        return
    else:
        got = fn(*deepcopy(args))
        if n == 1103:
            want = [0] * args[1]
            left = a
            i = 1
            while left:
                d = min(left, i)
                want[(i - 1) % len(want)] += d
                i += 1
                left -= d
        elif n == 1104:
            want = build_levels(a)
        elif n == 1105:
            best = math.inf
            for split in subsets(range(1, len(a))):
                cuts = (0,) + split + (len(a),)
                chunks = [a[i:j] for i, j in zip(cuts, cuts[1:])]
                if all(sum(x for x, y in row) <= args[1] for row in chunks):
                    best = min(best, sum(max(y for x, y in row) for row in chunks))
            want = best
        elif n == 1106:
            want = bool_result(a)
        elif n == 1108:
            want = "[.]".join(a.split("."))
        elif n == 1109:
            want = [
                sum(v for x, y, v in a if x <= i <= y) for i in range(1, args[1] + 1)
            ]
        elif n == 1124:
            want = max(
                (len(s) for s in segments(a) if sum(x > 8 for x in s) > len(s) // 2),
                default=0,
            )
        elif n == 1128:
            want = sum(x == y or x == y[::-1] for x, y in combinations(a, 2))
        elif n == 1129:
            dist = [[0] + [math.inf] * (a - 1) for _ in range(2)]
            for _ in range(2 * a):
                for c, roads in enumerate(args[1:]):
                    for u, v in roads:
                        dist[c][v] = min(dist[c][v], dist[1 - c][u] + 1)
            want = [min(x) if min(x) != math.inf else -1 for x in zip(*dist)]
        elif n == 1130:

            @lru_cache(None)
            def solve(xs):
                if len(xs) == 1:
                    return 0
                return min(
                    solve(xs[:i]) + solve(xs[i:]) + max(xs[:i]) * max(xs[i:])
                    for i in range(1, len(xs))
                )

            want = solve(tuple(a))
        elif n == 1131:
            want = max(
                abs(a[i] - a[j]) + abs(args[1][i] - args[1][j]) + abs(i - j)
                for i, j in combinations(range(len(a)), 2)
            )
        elif n == 1137:
            seq = [0, 1, 1]
            for _ in range(a):
                seq.append(sum(seq[-3:]))
            want = seq[a]
        elif n == 1139:

            def border(i, j, k):
                return all(
                    a[i + d][j]
                    and a[i + d][j + k - 1]
                    and a[i][j + d]
                    and a[i + k - 1][j + d]
                    for d in range(k)
                )

            want = max(
                (
                    k**2
                    for i in range(len(a))
                    for j in range(len(a[0]))
                    for k in range(1, min(len(a) - i, len(a[0]) - j) + 1)
                    if border(i, j, k)
                ),
                default=0,
            )
        elif n == 1140:
            want = game(a)
        elif n == 1144:
            want = zigzag(a)
        elif n == 1147:

            @lru_cache(None)
            def parts(s):
                if not s:
                    return 0
                return max(
                    [1]
                    + [
                        2 + parts(s[i:-i])
                        for i in range(1, len(s) // 2 + 1)
                        if s[:i] == s[-i:]
                    ]
                )

            want = parts(a)
        elif n == 1154:
            y, m, d = map(int, a.split("-"))
            want = d + sum(monthrange(y, j)[1] for j in range(1, m))
        elif n == 1155:
            _, k, target = args

            @lru_cache(None)
            def dice(i, v):
                if i == 0:
                    return int(v == 0)
                if v < i or v > i * k:
                    return 0
                return sum(dice(i - 1, v - j) for j in range(1, k + 1)) % 1000000007

            want = dice(a, target)
        elif n == 1160:
            want = sum(
                len(w) for w in a if all(w.count(c) <= args[1].count(c) for c in set(w))
            )
        elif n == 1162:
            land = [(i, j) for i, row in enumerate(a) for j, x in enumerate(row) if x]
            want = max(
                (
                    min(abs(i - x) + abs(j - y) for x, y in land)
                    for i, row in enumerate(a)
                    for j, c in enumerate(row)
                    if c == 0 and land
                ),
                default=-1,
            )
        elif n == 1163:
            want = max(segments(a))
        elif n == 1169:
            data = [s.split(",") for s in a]
            want = sorted(
                s
                for s, (name, tm, p, city) in zip(a, data)
                if int(p) > 1000
                or any(
                    name == w and abs(int(tm) - int(h)) <= 60 and dest != city
                    for w, h, _, dest in data
                )
            )
        elif n == 1170:

            def freq(w):
                return Counter(w)[sorted(w)[0]]

            want = [sum(freq(s) > freq(q) for s in args[1]) for q in a]
        elif n == 1175:
            primes = [x for x in range(2, a + 1) if all(x % i for i in range(2, x))]
            if a <= 8:
                want = sum(
                    all(p[x - 1] in primes for x in primes)
                    for p in permutations(range(1, a + 1))
                )
            else:
                want = (
                    math.prod(range(1, len(primes) + 1))
                    * math.prod(range(1, a - len(primes) + 1))
                    % 1000000007
                )
        elif n == 1177:

            def cost(s):
                odd = [x for x, v in Counter(s).items() if v % 2]
                return len(odd) // 2

            want = [cost(a[i : j + 1]) <= k for i, j, k in args[1]]
        elif n == 1178:
            want = [sum(set(w) <= set(p) and p[0] in w for w in a) for p in args[1]]
        elif n == 1184:
            _, x, y = args

            def walk(i, j):
                return sum((a + a)[i : j if j >= i else j + len(a)])

            want = min(walk(x, y), walk(y, x))
        elif n == 1185:
            d, m, y = args
            old = y - (m < 3)
            day = (
                old
                + old // 4
                - old // 100
                + old // 400
                + [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4][m - 1]
                + d
            ) % 7
            want = "Sunday Monday Tuesday Wednesday Thursday Friday Saturday".split()[
                day
            ]
        elif n == 1186:
            want = max(
                sum(row) - min(0, min(row)) if len(row) > 1 else row[0]
                for row in segments(a)
            )
        elif n == 1187:

            @lru_cache(None)
            def solve(i, last):
                if i == len(a):
                    return 0
                return min(
                    (
                        int(x != a[i]) + solve(i + 1, x)
                        for x in [a[i]] + args[1]
                        if x > last
                    ),
                    default=math.inf,
                )

            cost = solve(0, -1)
            want = cost if cost != math.inf else -1
        elif n == 1189:
            left = Counter(a)
            want = 0
            while not Counter("balloon") - left:
                want += 1
                left.subtract("balloon")
        elif n == 1190:
            want = a
            while "(" in want:
                want = re.sub(r"\(([a-z]*)\)", lambda m: m[1][::-1], want)
        elif n == 1191:
            want = max([0] + [sum(s) for s in segments(a * args[1])]) % 1000000007
        elif n == 1192:
            want = sorted(bridge(*args))
            got = sorted(map(sorted, got))
            if expected is not None:
                expected = sorted(map(sorted, expected))
        elif n == 1200:
            best = min(abs(x - y) for x, y in combinations(a, 2))
            want = sorted(
                sorted([x, y]) for x, y in combinations(a, 2) if abs(x - y) == best
            )
        else:
            raise AssertionError(n)
    if n == 1169:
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

    def expr(k):
        if k == 0 or ri(0, 3) == 0:
            return r.choice("tf")
        op = r.choice("!&|")
        return (
            op
            + "("
            + ",".join(expr(k - 1) for _ in range(1 if op == "!" else ri(1, 4)))
            + ")"
        )

    if n == 1154:
        for s in ["1900-03-01", "2000-02-29", "2016-12-31"]:
            yield [s]
    if n == 1169:
        yield [["bob,0,1000,aaa", "bob,0,1000,aaa", "bob,60,30,bbb", "bob,121,11,aaa"]]
    if n == 1171:
        yield [[0, 0, 0, 0]]
        yield [[2, -2, 1, 0, -1]]
    for trial in range(70):
        m = ri(1, 9)
        if n == 1103:
            yield [ri(1, 10000), m]
        elif n == 1104:
            yield [ri(1, 5000)]
        elif n == 1105:
            w = ri(1, 12)
            yield [[[ri(1, w), ri(1, 30)] for _ in range(m)], w]
        elif n == 1106:
            yield [expr(5)]
        elif n == 1108:
            yield [".".join(str(x) for x in [192, 0, 2, ri(1, 254)])]
        elif n == 1109:
            yield [[sorted(arr(2, 1, m)) + [ri(1, 50)] for _ in range(10)], m]
        elif n == 1123:
            yield [random_bst(r, m)]
        elif n == 1124:
            yield [arr(m * 2, 0, 16)]
        elif n == 1128:
            yield [[[ri(1, 6), ri(1, 6)] for _ in range(m * 2)]]
        elif n == 1129:
            yield [m] + [[arr(2, 0, m - 1) for _ in range(ri(0, 15))] for _ in range(2)]
        elif n == 1130:
            yield [arr(m + 1, 1, 15)]
        elif n == 1131:
            yield [arr(m + 1, -100, 100), arr(m + 1, -100, 100)]
        elif n == 1137:
            yield [ri(0, 37)]
        elif n == 1139:
            yield [[arr(m, 0, 1) for _ in range(ri(1, 9))]]
        elif n == 1140:
            yield [arr(m, 1, 30)]
        elif n == 1144:
            yield [arr(m, 1, 9)]
        elif n == 1145:
            k = m * 2 + 1
            p = tree(random_bst(r, k))
            for node, v in zip(nodes(p), r.sample(range(1, k + 1), k)):
                node.val = v
            yield [serialize(p), k, ri(1, k)]
        elif n == 1146:
            ops = ["SnapshotArray"]
            data = [[m]]
            snaps = 0
            for i in range(35):
                x = r.choice(["snap", "set", "set"] + (["get", "get"] if snaps else []))
                ops.append(x)
                if x == "snap":
                    data.append([])
                    snaps += 1
                elif x == "set":
                    data.append([r.randrange(m), ri(0, 100)])
                else:
                    data.append([r.randrange(m), r.randrange(snaps)])
            yield [ops, data]
        elif n == 1147:
            yield [word(m * 2, "aab")]
        elif n in (1154, 1185):
            year = ri(1900, 2019) if n == 1154 else ri(1971, 2100)
            month = ri(1, 12)
            day = ri(1, monthrange(year, month)[1])
            yield (
                [date(year, month, day).isoformat()]
                if n == 1154
                else [day, month, year]
            )
        elif n == 1155:
            yield [m, ri(1, 7), ri(1, m * 7 + 2)]
        elif n == 1157:
            seq = arr(m * 3, 1, ri(1, 4))
            queries = []
            for i in range(35):
                a, b = sorted(arr(2, 0, len(seq) - 1))
                queries.append([a, b, ri((b - a + 1) // 2 + 1, b - a + 1)])
            yield [["MajorityChecker"] + ["query"] * len(queries), [[seq]] + queries]
        elif n == 1160:
            yield [[word(ri(1, 6)) for _ in range(m)], word(m)]
        elif n == 1161:
            p = tree(random_bst(r, m))
            for v in nodes(p):
                v.val = ri(-20, 20)
            yield [serialize(p)]
        elif n == 1162:
            yield [[arr(m, 0, 1) for _ in range(m)]]
        elif n == 1163:
            yield [word(m * 4)]
        elif n == 1169:
            yield [
                [
                    f"{word(1)},{ri(0, 240)},{ri(0, 2000)},{word(1)}"
                    for i in range(m * 2)
                ]
            ]
        elif n == 1170:
            yield [[word(ri(1, 10)) for _ in range(m)] for _ in range(2)]
        elif n == 1171:
            yield [arr(m, -3, 3)]
        elif n == 1172:
            ops = ["DinnerPlates"]
            data = [[ri(1, 5)]]
            for _ in range(75):
                op = r.choice(["push", "push", "pop", "popAtStack"])
                ops.append(op)
                data.append(
                    [ri(1, 100)] if op == "push" else [] if op == "pop" else [ri(0, 20)]
                )
            yield [ops, data]
        elif n == 1175:
            yield [ri(1, 100)]
        elif n == 1177:
            yield [
                word(m * 2),
                [sorted(arr(2, 0, m * 2 - 1)) + [ri(0, 2)] for _ in range(12)],
            ]
        elif n == 1178:
            abc = "abcdefghij"
            yield [
                [word(ri(4, 14), abc) for _ in range(15)],
                ["".join(r.sample(abc, 7)) for _ in range(m)],
            ]
        elif n == 1184:
            yield [arr(m, 0, 100), r.randrange(m), r.randrange(m)]
        elif n == 1186:
            yield [arr(m, -15, 15)]
        elif n == 1187:
            yield [arr(m, 0, 15), arr(ri(1, 10), 0, 15)]
        elif n == 1189:
            letters = list("balloon" * m + word(m * 2, "balonx"))
            r.shuffle(letters)
            yield ["".join(letters)]
        elif n == 1190:
            s = word(m)
            for _ in range(ri(1, 5)):
                s = word(ri(0, 2)) + "(" + s + ")" + word(ri(0, 2))
            yield [s]
        elif n == 1191:
            yield [arr(m, -10, 10), ri(1, 6)]
        elif n == 1192:
            k = m + 1
            edges = {(r.randrange(i), i) for i in range(1, k)}
            edges.update(e for e in combinations(range(k), 2) if ri(0, 5) == 0)
            yield [k, list(map(list, sorted(edges)))]
        elif n == 1200:
            yield [r.sample(range(-30, 40), m + 1)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1103,
        1104,
        1105,
        1106,
        1108,
        1109,
        1123,
        1124,
        1128,
        1129,
        1130,
        1131,
        1137,
        1139,
        1140,
        1144,
        1145,
        1146,
        1147,
        1154,
        1155,
        1157,
        1160,
        1161,
        1162,
        1163,
        1169,
        1170,
        1171,
        1172,
        1175,
        1177,
        1178,
        1184,
        1185,
        1186,
        1187,
        1189,
        1190,
        1191,
        1192,
        1200,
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
