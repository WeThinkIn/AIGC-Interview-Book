"""Cross-check remaining LCP examples with small exhaustive state spaces."""

from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import permutations, combinations, product, accumulate, groupby
from pathlib import Path
from copy import deepcopy
import sys, random, unittest, math

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode
from test_lcr_a import random_bst
from test_core import serialize

BATCH = Batch("lcp_last", dict(TreeNode=TreeNode))
MOD = 1000000007


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


def children(root):
    return [p for p in (root.left, root.right) if p]


def best_color(root, k):
    def feasible(items):
        pset = set(items)

        def visit(p):
            if p not in pset:
                return 0
            return 1 + sum(visit(q) for q in children(p))

        return all(visit(p) <= k for p in pset)

    return max(sum(p.val for p in g) for g in subsets(nodes(root)) if feasible(g))


def lamps(root):
    data = nodes(root)
    masks = {p: 1 << i for i, p in enumerate(data)}
    moves = set()
    for p in data:
        moves.add(masks[p])
        moves.add(sum(masks[q] for q in nodes(p)))
        moves.add(masks[p] + sum(masks[q] for q in children(p)))
    a = sum(masks[p] for p in data if p.val)
    dist = {a: 0}
    q = deque([a])
    while q:
        v = q.popleft()
        if not v:
            return dist[v]
        for x in moves:
            if v ^ x not in dist:
                dist[v ^ x] = dist[v] + 1
                q.append(v ^ x)


def flips(board):
    h, w = len(board), len(board[0])
    black = {(i, j) for i in range(h) for j in range(w) if board[i][j] == "X"}
    white = {(i, j) for i in range(h) for j in range(w) if board[i][j] == "O"}
    turned = set()
    for i, j in white:
        for x, y in [(1, 0), (0, 1), (1, 1), (1, -1)]:

            def endpoint(d):
                u, v = i, j
                while (u, v) in white:
                    u += d * x
                    v += d * y
                return (u, v) in black

            if endpoint(1) and endpoint(-1):
                turned.add((i, j))
    return turned


def best_flip(a):
    best = 0
    for i, row in enumerate(a):
        for j, c in enumerate(row):
            if c != ".":
                continue
            board = [list(row) for row in a]
            board[i][j] = "X"
            score = 0
            while updates := flips(board):
                score += len(updates)
                for x, y in updates:
                    board[x][y] = "X"
            best = max(best, score)
    return best


def encode(parents):
    children = defaultdict(list)
    for i, p in enumerate(parents):
        children[p].append(i)

    def options(i):
        for order in permutations(children[i]):
            for groups in product(*(options(j) for j in order)):
                yield "".join("0" + part + "1" for part in groups)

    return min(s.rstrip("1") for s in options(0))


def keyboard(k, n):
    # Count all possible multiplicity histograms, then label and permute positions.
    def visit(count, letters, length, weights, ways):
        if count > k:
            if not length:
                yield ways * math.factorial(n) // weights
            return
        for j in range(min(letters, length // count) + 1):
            yield from visit(
                count + 1,
                letters - j,
                length - count * j,
                weights * math.factorial(count) ** j,
                ways * math.comb(letters, j),
            )

    return sum(visit(1, 26, n, 1, 1)) % MOD


def check(t, n, fn, args, expected, public):
    n = int(n[4:])
    a = args[0]
    if n in (34, 44, 64, 67):
        root = tree(a)
        if n == 34:
            want = best_color(root, args[1])
        elif n == 44:
            want = len(set(a) - {None})
        elif n == 64:
            want = lamps(root)
        else:

            def expand(p):
                if not p:
                    return None
                return TreeNode(
                    p.val,
                    TreeNode(-1, expand(p.left), None) if p.left else None,
                    TreeNode(-1, None, expand(p.right)) if p.right else None,
                )

            want = serialize(expand(root))
        got = fn(root, *args[1:])
        if n == 67:
            got = serialize(got)
    else:
        got = fn(*deepcopy(args))
        if n == 1:
            want = len([j for j in range(3) if args[1][j] == a[j]])
        elif n == 2:
            f = Fraction(a[-1])
            for x in a[-2::-1]:
                f = x + 1 / f
            want = [f.numerator, f.denominator]
        elif n == 3:
            _, obs, x, y = args
            i = j = 0
            want = False
            for step in range(x + y + 1):
                if [i, j] in obs:
                    break
                if (i, j) == (x, y):
                    want = True
                    break
                if a[step % len(a)] == "R":
                    i += 1
                else:
                    j += 1
        elif n == 5:
            _, edges, ops = args
            direct = defaultdict(list)
            for u, v in edges:
                direct[u].append(v)

            def team(x):
                return [x] + [w for p in direct[x] for w in team(p)]

            cash = [0] * (a + 1)
            want = []
            for op in ops:
                if op[0] == 3:
                    want.append(sum(cash[j] for j in team(op[1])) % MOD)
                else:
                    for j in [op[1]] if op[0] == 1 else team(op[1]):
                        cash[j] += op[2]
        elif n == 6:
            want = sum(min(i for i in range(11) if 2 * i >= v) for v in a)
        elif n == 7:
            _, edge, k = args
            players = [0]
            for step in range(k):
                players = [v for p in players for u, v in edge if p == u]
            want = players.count(a - 1)
        elif n == 9:
            d = {0: 0}
            q = deque([0])
            while q:
                i = q.popleft()
                if i >= len(a):
                    want = d[i]
                    break
                for j in list(range(i)) + [i + a[i]]:
                    if j not in d:
                        d[j] = d[i] + 1
                        q.append(j)
        elif n == 11:
            ids = sorted(range(len(a)), key=a.__getitem__)
            groups = [list(group) for _, group in groupby(ids, key=a.__getitem__)]
            matches = [
                sum(i == j for i, j in zip(ids, sum(items, ())))
                for items in product(*(permutations(g) for g in groups))
            ]
            want = Fraction(sum(matches), len(matches))
        elif n == 17:
            x, y = 1, 0
            for c in a:
                if c == "A":
                    x = 2 * x + y
                else:
                    y = 2 * y + x
            want = x + y
        elif n == 18:
            want = sum(x + y <= args[2] for x in a for y in args[1]) % MOD
        elif n == 19:
            want = min(
                a[:i].count("y") + a[i:j].count("r") + a[j:].count("y")
                for i, j in combinations(range(1, len(a)), 2)
            )
        elif n == 22:
            possibilities = {
                tuple(i in rows or j in cols for i in range(a) for j in range(a))
                for rows, cols in product(subsets(range(a)), repeat=2)
            }
            want = sum(sum(row) == args[1] for row in possibilities)
        elif n == 24:
            want = []
            for j in range(1, len(a) + 1):
                want.append(
                    min(
                        sum(abs(v - (start + i)) for i, v in enumerate(a[:j]))
                        for start in range(min(a) - len(a), max(a) + 1)
                    )
                    % MOD
                )
        elif n == 25:
            want = keyboard(*args)
        elif n == 28:
            want = sum(x + y <= args[1] for x, y in combinations(a, 2)) % MOD
        elif n == 29:
            i = j = d = 0
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
            seen = set()
            while (i, j) != tuple(args[1:]):
                seen.add((i, j))
                while True:
                    dx, dy = directions[d]
                    if (
                        0 <= i + dx < a
                        and 0 <= j + dy < a
                        and (i + dx, j + dy) not in seen
                    ):
                        i += dx
                        j += dy
                        break
                    d = (d + 1) % 4
            want = len(seen) % 9 + 1
        elif n == 30:
            candidates = [j for j, v in enumerate(a) if v < 0]

            def possible(g):
                arr = [v for j, v in enumerate(a) if j not in g] + [a[j] for j in g]
                return min(accumulate(arr)) >= 0

            want = next((len(g) for g in subsets(candidates) if possible(g)), -1)
        elif n == 33:
            vat = args[1]
            want = min(
                sum(u - x for u, x in zip(tup, a))
                + max([0] + [(y + x - 1) // x for x, y in zip(tup, vat) if y])
                for tup in product(
                    *(range(max(x, int(y > 0)), max(x, y) + 1) for x, y in zip(a, vat))
                )
            )
        elif n == 39:
            stock = sum(a, [])
            want = 0
            for c in sum(args[1], []):
                if c in stock:
                    stock.remove(c)
                else:
                    want += 1
        elif n == 41:
            want = best_flip(a)
        elif n == 50:
            arr = a[:]
            for x, y in args[1]:
                delta = arr[x] // 2
                arr = [
                    v + (i == y) * delta - (i == x) * delta for i, v in enumerate(arr)
                ]
            want = max(arr) - min(arr)
        elif n == 51:
            _, req, benefit, limit = args
            want = max(
                [
                    sum(benefit[i][0] for i in g)
                    for g in subsets(range(len(req)))
                    if sum(benefit[i][1] for i in g) >= limit
                    and all(sum(req[i][j] for i in g) <= a[j] for j in range(5))
                ]
                + [-1]
            )
        elif n == 55:
            want = sum(a[i] * len(range(0, q, args[2])) for i, q in args[1])
        elif n == 61:

            def trends(vals):
                return [(v > w) - (v < w) for w, v in zip(vals, vals[1:])]

            equal = [x == y for x, y in zip(trends(a), trends(args[1]))]
            want = max((len(list(g)) for flag, g in groupby(equal) if flag), default=0)
        elif n == 62:
            places = set(sum(a, []))
            want = next(
                (
                    p
                    for p in places
                    if all(x != p for x, y in a)
                    and all([q, p] in a for q in places if q != p)
                ),
                -1,
            )
        elif n == 66:
            want = sum(max(v.count(c) for v in a) for c in set("".join(a)))
        elif n == 68:
            want = sum(
                max(Counter(a[i:j]).values()) <= args[1]
                for i, j in combinations(range(len(a) + 1), 2)
            )
        elif n == 72:
            want = a[:]
            while len(want) > len(a) // 2:
                i = min(range(len(want) - 1), key=lambda i: sum(want[i : i + 2]))
                want[i : i + 2] = [sum(want[i : i + 2])]
        elif n == 77:
            sizes = Counter(a)
            want = max(
                sum(sizes[z] for z in range(i, j + 1))
                for i in sizes
                for j in sizes
                if i <= j and all(z in sizes for z in range(i, j + 1))
            )
        elif n == 78:
            gaps = [v[0] - u[1] for u, v in zip(a, a[1:])]
            want = max(
                min(gaps[j] - p[j] + p[j + 1] for j in range(len(gaps) - 1))
                for p in product([0], *(range(v + 1) for v in gaps[1:-1]), [gaps[-1]])
            )
        elif n == 79:
            pos = {(0, 0): 0}
            for c in args[1]:
                pos = {
                    (i, j): min(
                        v + abs(i - x) + abs(j - y) + 1 for (x, y), v in pos.items()
                    )
                    for i, row in enumerate(a)
                    for j, x in enumerate(row)
                    if x == c
                }
                if not pos:
                    break
            want = min(pos.values(), default=-1)
        elif n == 80:
            want = encode(a)
        else:
            raise AssertionError(n)
    t.assertEqual(got, want)
    if expected is not None:
        t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint
    n = int(n[4:])

    def word(k, letters="abc"):
        return "".join(r.choices(letters, k=k))

    if n == 25:
        for k in range(1, 6):
            for size in (1, 5, 11, 25, 26 * k):
                yield [k, size]
        return
    if n == 22:
        for s in range(1, 5):
            for v in range(s * s + 1):
                yield [s, v]
        return
    if n == 72:
        for row in product([1, 2], repeat=7):
            yield [list(row)]
    for _ in range(75):
        k = ri(1, 9)

        def arr(size, lo=1, hi=8):
            return [ri(lo, hi) for _ in range(size)]

        if n == 1:
            yield [arr(3, 1, 3), arr(3, 1, 3)]
        elif n == 2:
            yield [arr(k - 1, 0, 10) + [ri(1, 9)]]
        elif n == 3:
            c = word(k, "UR") + "UR"
            path = [(c[:i].count("R"), c[:i].count("U")) for i in range(1, len(c) + 1)]
            x, y = r.choice(path) if ri(0, 1) else (ri(0, 20), ri(0, 20))
            yield [
                c,
                [[i, j] for i, j in r.sample(path, ri(0, k)) if (i, j) != (x, y)],
                x,
                y,
            ]
        elif n == 5:
            edges = [[ri(1, i - 1), i] for i in range(2, k + 1)]
            ops = []
            for j in range(70):
                op = ri(1, 3)
                ops.append([op, ri(1, k)] + ([] if op == 3 else [ri(1, 5000)]))
            yield [k, edges, ops]
        elif n == 6:
            yield [arr(ri(1, 4), 1, 10)]
        elif n == 7:
            k = ri(2, 6)
            yield [
                k,
                [
                    list(x)
                    for x in r.sample(
                        list(permutations(range(k), 2)), ri(1, k * (k - 1))
                    )
                ],
                ri(1, 5),
            ]
        elif n == 9:
            yield [arr(ri(1, 60))]
        elif n == 11:
            yield [arr(ri(1, 7), 1, 5)]
        elif n == 17:
            yield [word(ri(0, 10), "AB")]
        elif n == 18:
            yield [arr(k), arr(ri(1, 9)), ri(1, 15)]
        elif n == 19:
            yield [word(k + 2, "ry")]
        elif n == 24:
            yield [arr(k, 1, 19)]
        elif n == 28:
            yield [arr(k + 1), ri(1, 20)]
        elif n == 29:
            yield [k, r.randrange(k), r.randrange(k)]
        elif n == 30:
            yield [arr(k, -7, 8)]
        elif n == 33:
            u = ri(1, 4)
            yield [arr(u, 0, 5), arr(u, 0, 7)]
        elif n in (34, 44, 64, 67):
            data = random_bst(r, k)
            if n in (44, 64):
                data = [
                    (ri(0, 1) if n == 64 else ri(1, 4)) if v is not None else None
                    for v in data
                ]
            yield [data, ri(1, 6)] if n == 34 else [data]
        elif n == 39:
            w = ri(1, 5)
            yield [[[ri(1, 9) for i in range(w)] for j in range(k)] for _ in range(2)]
        elif n == 41:
            while True:
                h, w = ri(1, 5), ri(1, 5)
                board = [word(w, ".OX.") for i in range(h)]
                if "." in "".join(board) and not flips(board):
                    break
            yield [board]
        elif n == 50:
            yield [
                arr(k, 0, 1000),
                [[r.randrange(k), r.randrange(k)] for j in range(20)],
            ]
        elif n == 51:
            count = ri(1, 7)
            yield [
                arr(5, 0, 20),
                [arr(5, 0, 5) for _ in range(count)],
                [arr(2, 0, 20) for _ in range(count)],
                ri(1, 60),
            ]
        elif n == 55:
            yield [arr(k), [[r.randrange(k), ri(1, 100)] for _ in range(10)], ri(1, 10)]
        elif n == 61:
            yield [arr(k, -4, 4), arr(k, -4, 4)]
        elif n == 62:
            group = ri(2, 8)
            yield [
                [
                    list(x)
                    for x in r.sample(
                        list(permutations(range(group), 2)), ri(1, group * (group - 1))
                    )
                ]
            ]
        elif n == 66:
            yield [[word(ri(1, 12)) for _ in range(k)]]
        elif n == 68:
            yield [arr(ri(1, 22), 1, 4), ri(1, 5)]
        elif n == 72:
            yield [arr(ri(2, 60))]
        elif n == 77:
            yield [arr(k)]
        elif n == 78:
            intervals = []
            pos = 0
            for i in range(ri(3, 7)):
                intervals.append([pos, pos + ri(1, 8)])
                pos = intervals[-1][1] + ri(0, 6)
            yield [intervals]
        elif n == 79:
            w = ri(1, 6)
            yield [[word(w) for i in range(k)], word(ri(1, 13))]
        elif n == 80:
            yield [[-1] + [r.randrange(i) for i in range(1, min(8, k))]]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        "LCP 01",
        "LCP 02",
        "LCP 03",
        "LCP 05",
        "LCP 06",
        "LCP 07",
        "LCP 09",
        "LCP 11",
        "LCP 17",
        "LCP 18",
        "LCP 19",
        "LCP 22",
        "LCP 24",
        "LCP 25",
        "LCP 28",
        "LCP 29",
        "LCP 30",
        "LCP 33",
        "LCP 34",
        "LCP 39",
        "LCP 41",
        "LCP 44",
        "LCP 50",
        "LCP 51",
        "LCP 55",
        "LCP 61",
        "LCP 62",
        "LCP 64",
        "LCP 66",
        "LCP 67",
        "LCP 68",
        "LCP 72",
        "LCP 77",
        "LCP 78",
        "LCP 79",
        "LCP 80",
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
