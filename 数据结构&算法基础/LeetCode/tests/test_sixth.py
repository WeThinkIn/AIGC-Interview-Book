"""Check CN examples and independent oracles for 501 to 600."""

import sys, unittest, random, re
from collections import Counter, deque
from copy import deepcopy
from itertools import combinations, permutations, product, groupby, accumulate
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode
from test_lcr_a import random_bst
from test_core import serialize

BATCH = Batch("sixth", dict(TreeNode=TreeNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


def modes(values):
    c = Counter(values)
    return sorted(x for x, n in c.items() if n == max(c.values()))


def washer(a):
    if sum(a) % len(a):
        return -1
    target = (sum(a) // len(a),) * len(a)
    q = deque([(tuple(a), 0)])
    seen = {tuple(a)}
    while q:
        s, dist = q.popleft()
        if s == target:
            return dist
        directions = [
            [j for j in (i - 1, i, i + 1) if 0 <= j < len(a)] if x else [i]
            for i, x in enumerate(s)
        ]
        for dest in product(*directions):
            nxt = list(s)
            for i, j in enumerate(dest):
                nxt[i] -= 1
                nxt[j] += 1
            nxt = tuple(nxt)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, dist + 1))


def reveal(board, start):
    m, n = len(board), len(board[0])
    bombs = {(i, j) for i in range(m) for j in range(n) if board[i][j] == "M"}
    if tuple(start) in bombs:
        board[start[0]][start[1]] = "X"
        return board

    def near(i, j):
        return {
            (x, y)
            for x in range(m)
            for y in range(n)
            if max(abs(i - x), abs(j - y)) == 1
        }

    def show(i, j):
        if board[i][j] != "E":
            return
        adjacent = near(i, j)
        c = len(adjacent & bombs)
        if c:
            board[i][j] = str(c)
        else:
            board[i][j] = "B"
            for x, y in adjacent:
                show(x, y)

    show(*start)
    return board


@lru_cache(None)
def boxes(vals):
    return max(
        (
            (j - i) ** 2 + boxes(vals[:i] + vals[j:])
            for i in range(len(vals))
            for j in range(i + 1, len(vals) + 1)
            if len(set(vals[i:j])) == 1
        ),
        default=0,
    )


def division(seq):
    if len(seq) == 1:
        return {Fraction(seq[0])}
    return {
        x / y
        for i in range(1, len(seq))
        for x in division(seq[:i])
        for y in division(seq[i:])
    }


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (501, 508, 530, 563, 572):
        root = tree(a)
        ns = nodes(root)
        before = [(p, p.left, p.right, p.val) for p in ns]
        values = [p.val for p in ns]
        if n == 572:
            target = tree(args[1])
            want = any(serialize(p) == serialize(target) for p in ns)
            got = fn(root, target)
        else:

            def total(root):
                return sum(p.val for p in nodes(root))

            if n == 501:
                want = modes(values)
            elif n == 508:
                want = modes(map(total, ns))
            elif n == 530:
                want = min(abs(x - y) for x, y in combinations(values, 2))
            elif n == 563:
                want = sum(abs(total(p.left) - total(p.right)) for p in ns)
            got = fn(root)
        t.assertEqual([(p, p.left, p.right, p.val) for p in ns], before)
    else:
        inp = deepcopy(args)
        got = fn(a) if n == 591 else fn(*inp)
        if n == 502:
            k, w, profit, price = args

            @lru_cache(None)
            def best(cash, remain, left):
                if not left:
                    return cash
                return max(
                    [cash]
                    + [
                        best(cash + profit[i], remain - {i}, left - 1)
                        for i in remain
                        if price[i] <= cash
                    ]
                )

            want = best(w, frozenset(range(len(price))), k)
        elif n == 503:
            want = [
                next((y for y in a[i + 1 :] + a[:i] if y > x), -1)
                for i, x in enumerate(a)
            ]
        elif n == 504:
            t.assertRegex(got, r"^(?:0|-?[1-6][0-6]*)$")
            t.assertEqual(int(got, 7), a)
            want = got
        elif n == 506:
            ranks = [sum(y > x for y in a) + 1 for x in a]
            want = [
                {1: "Gold Medal", 2: "Silver Medal", 3: "Bronze Medal"}.get(x, str(x))
                for x in ranks
            ]
        elif n == 507:
            want = sum(i for i in range(1, a) if a % i == 0) == a
        elif n == 509:
            want = round((((1 + 5**0.5) / 2) ** a - ((1 - 5**0.5) / 2) ** a) / 5**0.5)
        elif n == 514:
            costs = {0: 0}
            for c in args[1]:
                costs = {
                    i: min(
                        v + 1 + min((i - j) % len(a), (j - i) % len(a))
                        for j, v in costs.items()
                    )
                    for i, x in enumerate(a)
                    if x == c
                }
            want = min(costs.values())
        elif n == 516:
            want = max(len(s) for s in subsets(a) if s == s[::-1])
        elif n == 517:
            want = washer(a)
        elif n == 518:

            @lru_cache(None)
            def coins(i, total):
                if i == len(args[1]):
                    return int(total == 0)
                return sum(coins(i + 1, j) for j in range(total, -1, -args[1][i]))

            want = coins(0, a)
        elif n == 520:
            want = a == a.upper() or a == a.lower() or a == a.capitalize()
        elif n in (521, 522):
            freq = Counter()
            for word in args if n == 521 else a:
                freq.update(set(subsets(word)))
            want = max((len(s) for s, count in freq.items() if count == 1), default=-1)
        elif n == 523:
            want = any(
                sum(a[i:j]) % args[1] == 0
                for i in range(len(a))
                for j in range(i + 2, len(a) + 1)
            )
        elif n == 524:
            valid = {"".join(s) for s in subsets(a)}
            want = min(
                (x for x in args[1] if x in valid),
                key=lambda x: (-len(x), x),
                default="",
            )
        elif n == 526:
            want = sum(
                all(i % x == 0 or x % i == 0 for i, x in enumerate(p, 1))
                for p in permutations(range(1, a + 1))
            )
        elif n == 529:
            want = reveal(*args)
        elif n == 532:
            want = len(
                {
                    tuple(sorted((x, y)))
                    for x, y in combinations(a, 2)
                    if abs(x - y) == args[1]
                }
            )
        elif n == 537:
            x, y = (complex(z.replace("+-", "-").replace("i", "j")) for z in args)
            z = x * y
            want = f"{int(z.real)}+{int(z.imag)}i"
        elif n == 541:
            k = args[1]
            b = list(a)
            for i in range(0, len(a), 2 * k):
                j = min(i + k, len(a)) - 1
                while i < j:
                    b[i], b[j] = b[j], b[i]
                    i += 1
                    j -= 1
            want = "".join(b)
        elif n == 546:
            want = boxes(tuple(a))
        elif n == 551:
            want = (
                sum(c == "A" for c in a) <= 1
                and max([0] + [len(list(g)) for x, g in groupby(a) if x == "L"]) <= 2
            )

        elif n == 552:
            if a <= 9:
                want = sum(
                    s.count("A") <= 1 and "LLL" not in s
                    for s in map("".join, product("PAL", repeat=a))
                )
            else:
                f = [1, 2, 4]
                for i in range(3, a + 1):
                    f.append(sum(f[-3:]) % 1000000007)
                want = (f[a] + sum(f[i] * f[a - i - 1] for i in range(a))) % 1000000007
        elif n == 553:
            import ast

            def value(x):
                if isinstance(x, ast.Constant):
                    return Fraction(x.value)
                t.assertIsInstance(x, ast.BinOp)
                t.assertIsInstance(x.op, ast.Div)
                return value(x.left) / value(x.right)

            t.assertEqual(list(map(int, re.findall("[0-9]+", got))), a)
            t.assertEqual(value(ast.parse(got, mode="eval").body), max(division(a)))
            t.assertEqual(got.count("("), int(len(a) > 2))
            want = got
        elif n == 554:
            places = [set(accumulate(row)) for row in a]
            want = min(
                [len(a)]
                + [sum(j not in s for s in places) for j in range(1, sum(a[0]))]
            )
        elif n == 556:
            want = min(
                (
                    x
                    for x in (int("".join(p)) for p in permutations(str(a)))
                    if a < x < 1 << 31
                ),
                default=-1,
            )
        elif n == 557:
            want = " ".join(a[::-1].split()[::-1])
        elif n == 561:

            def pairs(a):
                if not a:
                    return 0
                return max(
                    min(a[0], a[i]) + pairs(a[1:i] + a[i + 1 :])
                    for i in range(1, len(a))
                )

            want = pairs(a)
        elif n == 564:
            x = int(a)
            for gap in range(1, 2000):
                found = [
                    str(z)
                    for z in (x - gap, x + gap)
                    if z >= 0 and str(z) == str(z)[::-1]
                ]
                if found:
                    want = found[0]
                    break
            else:
                t.fail("outside search range")
        elif n == 565:

            def cycle(i):
                seen = set()
                while i not in seen:
                    seen.add(i)
                    i = a[i]
                return len(seen)

            want = max(map(cycle, range(len(a))))
            t.assertEqual(inp, args)
        elif n == 566:
            _, r, c = args
            flat = sum(a, [])
            want = (
                a
                if len(flat) != r * c
                else [flat[i : i + c] for i in range(0, len(flat), c)]
            )
        elif n == 575:
            want = max(len(set(s)) for s in combinations(a, len(a) // 2))
        elif n == 576:
            h, w, k, x, y = args
            states = {(x, y): 1}
            want = 0
            for _ in range(k):
                nxt = Counter()
                for (i, j), cnt in states.items():
                    for u, v in DIRS:
                        if 0 <= i + u < h and 0 <= j + v < w:
                            nxt[i + u, j + v] += cnt
                        else:
                            want += cnt
                states = nxt
            want %= 10**9 + 7
        elif n == 581:
            different = [i for i, (x, y) in enumerate(zip(a, sorted(a))) if x != y]
            want = different[-1] - different[0] + 1 if different else 0
        elif n == 583:
            want = (
                len(a)
                + len(args[1])
                - 2 * max(map(len, set(subsets(a)) & set(subsets(args[1]))))
            )
        elif n == 591:
            want = expected if public else args[1]
        elif n == 592:
            f = sum(
                map(Fraction, a.replace("-", "+-").split("+")[int(a.startswith("-")) :])
            )
            want = f"{f.numerator}/{f.denominator}"
        elif n == 593:
            pts = [complex(x, y) for x, y in args]
            want = len(set(pts)) == 4 and any(
                z + (b - z) * 1j in pts and b + (b - z) * 1j in pts
                for z, b in permutations(pts, 2)
            )
        elif n == 594:
            want = max(
                (len(s) for s in subsets(a) if s and max(s) - min(s) == 1), default=0
            )
        elif n == 598:
            scores = [
                sum(i < x and j < y for x, y in args[2])
                for i in range(a)
                for j in range(args[1])
            ]
            want = scores.count(max(scores))
        elif n == 599:
            common = set(a) & set(args[1])
            f = lambda s: a.index(s) + args[1].index(s)
            want = sorted(s for s in common if f(s) == min(map(f, common)))
        elif n == 600:
            want = sum("11" not in bin(i) for i in range(a + 1))
        else:
            raise AssertionError(n)
    if n in (501, 508, 599):
        got = sorted(got)
        if expected is not None:
            expected = sorted(expected)
    t.assertEqual(got, want, args)
    if expected is not None:
        t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def seq(k, a=-5, b=5):
        return [ri(a, b) for _ in range(k)]

    def word(k, letters="abc"):
        return "".join(r.choices(letters, k=k))

    if n == 526:
        for i in range(1, 9):
            yield [i]
        return
    if n == 552:
        for i in (*range(1, 10), 20, 150, 99999, 100000):
            yield [i]
        return
    if n == 591:
        for x in (
            "<A></A>",
            "<ABCXYZABC> <A>1</A></ABCXYZABC>",
            "<A><![CDATA[<A>]]></A>",
            "<A><![CDATA[]]>><B></B></A>",
            "<A>></A>",
        ):
            yield [x, True]
        for x in (
            "<A>",
            "<a></a>",
            "<A></A><A></A>",
            "<A> <B> </A></B>",
            "<ABCXYZABCD></ABCXYZABCD>",
            "<A><![]></A>",
            "<A><![CDATA[aaa</A>",
            "<A><</A>",
            "<></>",
            "</A>",
            "x<A></A>",
            "<A></A> ",
            "<![CDATA[<A></A>]]>",
        ):
            yield [x, False]
        for _ in range(40):
            tag = word(ri(1, 9), "AB")
            nested = f"<{tag}>a<B></B><![CDATA[</A>]]></{tag}>"
            yield [nested, True]
            yield [nested[:-1], False]
        return
    if n == 564:
        for i in [
            1,
            2,
            9,
            10,
            11,
            12,
            99,
            100,
            101,
            121,
            999,
            1000,
            9999,
            10000,
            99999,
            100000,
        ]:
            yield [str(i)]
    for _ in range(50 if n not in (517, 546, 553, 556) else 22):
        k = ri(1, 8)
        if n in (501, 508, 530, 563, 572):
            a = random_bst(r, k + 1)
            if n == 501:
                a = [x // 50 if x else None for x in a]
            elif n not in (501, 530):
                a = [ri(-4, 4) if x else None for x in a]
            if n == 572:
                p = r.choice(nodes(tree(a)))
                b = serialize(p)
                if r.randrange(2):
                    b[0] += 10
                yield [a, b]
            else:
                yield [a]
        elif n == 502:
            yield [ri(1, k + 2), ri(0, 7), seq(k, 0, 7), seq(k, 0, 14)]
        elif n in (503, 581, 594):
            yield [seq(k)]
        elif n == 504:
            yield [ri(-10000000, 10000000)]
        elif n == 506:
            yield [r.sample(range(101), k)]
        elif n == 507:
            yield [r.choice([1, 6, 28, 496, 8128, ri(1, 5000)])]
        elif n == 509:
            yield [ri(0, 30)]
        elif n == 514:
            a = word(k)
            yield [a, word(ri(1, 12), a)]
        elif n == 516:
            yield [word(k + 3)]
        elif n == 517:
            yield [seq(ri(1, 4), 0, 3)]
        elif n == 518:
            yield [ri(0, 24), r.sample(range(1, 14), k)]
        elif n == 520:
            yield [word(k, "ABCabc")]
        elif n in (521, 583):
            yield [word(ri(1, 8)), word(k)]
        elif n == 522:
            yield [[word(ri(1, 6)) for _ in range(k + 1)]]
        elif n == 523:
            yield [seq(k, 0, 10), ri(1, 12)]
        elif n == 524:
            yield [word(ri(1, 10)), [word(ri(1, 5)) for _ in range(k)]]
        elif n == 529:
            m, w = ri(1, 6), ri(1, 6)
            yield [
                [list(word(w, "EEEEEM")) for i in range(m)],
                [r.randrange(m), r.randrange(w)],
            ]
        elif n == 532:
            yield [seq(k), ri(0, 5)]
        elif n == 537:
            yield [f"{ri(-100, 100)}+{ri(-100, 100)}i" for i in range(2)]
        elif n == 541:
            yield [word(ri(1, 20)), k]
        elif n == 546:
            yield [seq(k, 1, 4)]
        elif n == 551:
            yield [word(k, "PLA")]
        elif n == 553:
            yield [seq(ri(1, 6), 2, 9)]
        elif n == 554:
            width = ri(2, 10)
            wall = []
            for _ in range(k):
                cuts = (
                    [0]
                    + sorted(r.sample(range(1, width), r.randrange(width)))
                    + [width]
                )
                wall.append([y - x for x, y in zip(cuts, cuts[1:])])
            yield [wall]
        elif n == 556:
            yield [ri(1, 999999)]
        elif n == 557:
            yield [" ".join(word(ri(1, 5), "abc!'") for _ in range(k))]
        elif n in (561, 575):
            yield [seq(2 * ri(1, 4))]
        elif n == 564:
            yield [str(ri(1, 900000))]
        elif n == 565:
            yield [r.sample(range(k), k)]
        elif n == 566:
            h, w = ri(1, 4), ri(1, 5)
            yield [
                [seq(w) for i in range(h)],
                *r.choice([(1, h * w), (w, h), (k, ri(1, 6))]),
            ]
        elif n == 576:
            h, w = ri(1, 5), ri(1, 5)
            yield [h, w, r.choice([0, k, 15]), r.randrange(h), r.randrange(w)]
        elif n == 592:
            data = [Fraction(ri(1, 10), ri(1, 10)) for i in range(k)]
            yield [
                "".join(
                    r.choice("+-") + f"{z.numerator}/{z.denominator}" for z in data
                ).lstrip("+")
            ]
        elif n == 593:
            if r.randrange(2):
                yield [seq(2) for _ in range(4)]
            else:
                x, y = ri(-5, 5), ri(-5, 5)
                yield r.sample([[0, 0], [x, y], [-y, x], [x - y, x + y]], 4)
        elif n == 598:
            m, w = ri(1, 7), ri(1, 7)
            yield [m, w, [[ri(1, m), ri(1, w)] for _ in range(k - 1)]]
        elif n == 599:
            pool = list("abcdefghijkl")
            a, b = r.sample(pool, k), r.sample(pool, k)
            if not set(a) & set(b):
                b[0] = a[0]
            yield [a, b]
        elif n == 600:
            yield [ri(1, 8000)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        501,
        502,
        503,
        504,
        506,
        507,
        508,
        509,
        514,
        516,
        517,
        518,
        520,
        521,
        522,
        523,
        524,
        526,
        529,
        530,
        532,
        537,
        541,
        546,
        551,
        552,
        553,
        554,
        556,
        557,
        561,
        563,
        564,
        565,
        566,
        572,
        575,
        576,
        581,
        583,
        591,
        592,
        593,
        594,
        598,
        599,
        600,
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
