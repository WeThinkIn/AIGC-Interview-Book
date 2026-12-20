"""Arrays, sliding windows, string rules, data streams, and linked-list identities."""

import math, sys, random, unittest, string
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path

from local_batch import Batch
from test_hot100 import ListNode, linked, collect

BATCH = Batch("lcr_d", dict(ListNode=ListNode))


def pieces(a):
    return (a[i:j] for i, j in combinations(range(len(a) + 1), 2))


def calc(seq):
    items = list(reversed(seq))

    def value():
        c = items.pop(0)
        if c not in "+-/*" or len(c) > 1:
            return int(c)
        y = value()
        x = value()
        if c == "+":
            return x + y
        if c == "-":
            return x - y
        if c == "*":
            return x * y
        return math.trunc(x / y)

    return value()


def check(t, n, fn, args, expected, public):
    m = int(n.split()[1])
    a = args[0]
    if m in (13, 41, 42):
        names, values = args
        obj = fn(*deepcopy(values[0]))
        hist = []
        wants = [None]
        for op, params in zip(names[1:], values[1:], strict=True):
            if m == 13:
                data = values[0][0]
                i, j, u, v = params
                want = sum(sum(row[j : v + 1]) for row in data[i : u + 1])
            elif m == 41:
                hist.append(params[0])
                cut = hist[-values[0][0] :]
                want = sum(cut) / len(cut)
            else:
                hist.append(params[0])
                want = sum(x >= params[0] - 3000 for x in hist)
            t.assertAlmostEqual(getattr(obj, op)(*params), want, delta=1e-7)
            wants.append(want)
        if expected:
            t.assertEqual(len(expected), len(wants))
            for x, y in zip(expected[1:], wants[1:]):
                t.assertAlmostEqual(x, y, delta=1e-5)
        return
    if m in (25, 26, 136):
        head, nodes = linked(a)
        if m == 25:
            rest, rnodes = linked(args[1])
            answer = collect(fn(head, rest))
            t.assertTrue(set(answer).isdisjoint(nodes + rnodes))
            t.assertEqual(collect(head), nodes)
            t.assertEqual(collect(rest), rnodes)
            want = list(map(int, str(sum(int("".join(map(str, seq))) for seq in args))))
        elif m == 26:
            t.assertIsNone(fn(head))
            answer = collect(head)
            order = [
                i // 2 if i % 2 == 0 else len(a) - i // 2 - 1 for i in range(len(a))
            ]
            t.assertEqual(answer, [nodes[i] for i in order])
            want = [a[i] for i in order]
        else:
            answer = collect(fn(head, args[1]))
            t.assertEqual(answer, [p for p, x in zip(nodes, a) if x != args[1]])
            want = [x for x in a if x != args[1]]
        got = [p.val for p in answer]
    else:
        got = fn(*deepcopy(args))
        if m == 3:
            want = [bin(i).count("1") for i in range(a + 1)]
        elif m in (6, 179):
            possible = [
                (i, j)
                for i, j in combinations(range(len(a)), 2)
                if a[i] + a[j] == args[1]
            ]
            if m == 6:
                t.assertIn(tuple(got), possible)
            else:
                t.assertIn(tuple(sorted(got)), [(a[i], a[j]) for i, j in possible])
            return
        elif m == 8:
            want = min((len(p) for p in pieces(args[1]) if sum(p) >= a), default=0)
        elif m == 9:
            want = sum(math.prod(p) < args[1] for p in pieces(a))
        elif m == 11:
            want = max(
                (len(p) for p in pieces(a) if p.count(0) == p.count(1)), default=0
            )
        elif m == 12:
            want = next((i for i in range(len(a)) if sum(a[:i]) == sum(a[i + 1 :])), -1)
        elif m == 18:
            s = "".join(
                c.lower() for c in a if c in string.ascii_letters + string.digits
            )
            want = s == s[::-1]
        elif m == 19:
            want = any(
                x == x[::-1] for x in [a] + [a[:i] + a[i + 1 :] for i in range(len(a))]
            )
        elif m == 20:
            want = sum(p == p[::-1] for p in pieces(a))
        elif m == 32:
            want = a != args[1] and sorted(a) == sorted(args[1])
        elif m == 34:
            want = a == sorted(a, key=lambda w: [args[1].index(c) for c in w])
        elif m == 35:
            times = [int(s[:2]) * 60 + int(s[-2:]) for s in a]
            want = min(
                min(abs(x - y), 1440 - abs(x - y)) for x, y in combinations(times, 2)
            )
        elif m == 36:
            want = calc(a)
        elif m == 37:
            want = a[:]
            while True:
                i = next(
                    (i for i in range(len(want) - 1) if want[i] > 0 > want[i + 1]), None
                )
                if i is None:
                    break
                x, y = want[i : i + 2]
                want[i : i + 2] = [x] if x + y > 0 else [y] if x + y < 0 else []
        elif m == 126:
            fib = [0, 1]
            while len(fib) <= a:
                fib.append((fib[-1] + fib[-2]) % 1000000007)
            want = fib[a]
        else:
            raise AssertionError(m)
    t.assertEqual(got, want, args)
    if expected is not None:
        t.assertEqual(got, expected)


def generate(n):
    m = int(n.split()[1])
    r = random.Random(101404 + m)
    ri = r.randint

    def word(size, letters="abc"):
        return "".join(r.choices(letters, k=size))

    def seq(k, lo=1, hi=9):
        return [ri(lo, hi) for _ in range(k)]

    if m == 126:
        for i in range(101):
            yield [i]
        return
    if m in (19, 20):
        for size in range(1, 10):
            for s in product("ab", repeat=size):
                yield ["".join(s)]
        return
    for _ in range(100):
        k = ri(2, 18)
        if m == 3:
            yield [ri(0, 1800)]
        elif m in (6, 179):
            a = sorted(seq(k, 1, 1000))
            target = sum(r.sample(a, 2))
            if m == 6 and sum(x + y == target for x, y in combinations(a, 2)) != 1:
                continue
            yield [a, target]
        elif m == 8:
            yield [ri(1, 90), seq(k)]
        elif m == 9:
            yield [seq(k), ri(0, 100)]
        elif m == 11:
            yield [seq(k, 0, 1)]
        elif m == 12:
            yield [seq(k, -8, 8)]
        elif m == 13:
            h = ri(1, 12)
            w = ri(1, 12)
            grid = [seq(w, -10, 10) for _ in range(h)]
            values = [[grid]]
            for i in range(20):
                x, u = sorted(seq(2, 0, h - 1))
                y, v = sorted(seq(2, 0, w - 1))
                values.append([x, y, u, v])
            yield [["NumMatrix"] + ["sumRegion"] * 20, values]
        elif m == 18:
            a = word(k, "aBc12A +-?.")
            yield [a if k % 2 else a + a[::-1].swapcase()]
        elif m == 25:
            yield [list(map(int, str(ri(0, 10**k)))), list(map(int, str(ri(0, 10**k))))]
        elif m == 26:
            yield [seq(ri(1, 100))]
        elif m == 32:
            s = word(k)
            yield [s, r.choice((s, "".join(r.sample(s, len(s))), word(k)))]
        elif m == 34:
            yield [
                [word(ri(1, 6)) for _ in range(ri(1, 8))],
                "".join(r.sample(string.ascii_lowercase, 26)),
            ]
        elif m == 35:
            yield [[f"{ri(0, 23):02d}:{ri(0, 59):02d}" for _ in range(k)]]
        elif m == 36:
            tokens = [str(ri(-7, 7))]
            for j in range(min(k, 7)):
                value = str(r.choice([-4, -2, -1, 1, 2, 3, 4]))
                tokens.extend([value, r.choice("+-*/")])
            yield [tokens]
        elif m == 37:
            yield [[r.choice([-8, -4, -2, -1, 1, 2, 4, 8]) for _ in range(k)]]
        elif m == 41:
            yield [
                ["MovingAverage"] + ["next"] * k,
                [[ri(1, 12)]] + [[i] for i in seq(k, -500, 500)],
            ]
        elif m == 42:
            yield [
                ["RecentCounter"] + ["ping"] * k,
                [[]] + [[v] for v in sorted(r.sample(range(1, 10000), k))],
            ]
        elif m == 136:
            a = r.sample(range(-100, 100), k)
            yield [a, r.choice(a)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        "LCR 003",
        "LCR 006",
        "LCR 008",
        "LCR 009",
        "LCR 011",
        "LCR 012",
        "LCR 013",
        "LCR 018",
        "LCR 019",
        "LCR 020",
        "LCR 025",
        "LCR 026",
        "LCR 032",
        "LCR 034",
        "LCR 035",
        "LCR 036",
        "LCR 037",
        "LCR 041",
        "LCR 042",
        "LCR 126",
        "LCR 136",
        "LCR 179",
    ]
)
for key in sorted(required):
    setattr(
        CandidateTests,
        "test_" + str(key).replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )

if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
