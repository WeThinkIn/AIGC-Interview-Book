"""Differential and property checks for the 55 non-Hot-100 questions among 1–100."""

import itertools as it
import json
import math
import os
import posixpath
import random
import re
import sys
import unittest
from collections import Counter, deque
from copy import deepcopy
from functools import cache
from pathlib import Path

from local_batch import Batch
from test_hot100 import ListNode, TreeNode, linked, collect, tree, nodes

BATCH = Batch("core", dict(ListNode=ListNode, TreeNode=TreeNode))
EXPECTED = set(range(1, 101)) - {
    int(q["question_id"])
    for q in json.loads(
        (
            Path(__file__).resolve().parents[1] / "tests/hot100_inputs.json"
        ).read_text()
    )["questions"]
}
LOW, HIGH = -(1 << 31), (1 << 31) - 1


def roman(number):
    pieces = []
    for size, label in [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ]:
        n, number = divmod(number, size)
        pieces.append(n * label)
    return "".join(pieces)


NUMERALS = {roman(i): i for i in range(1, 4000)}


def serialize(node):
    q = deque([node])
    out = []
    while q:
        x = q.popleft()
        if x is None:
            out.append(None)
        else:
            out.append(x.val)
            q.extend((x.left, x.right))
        if len(out) > 10000:
            raise ValueError("cycle")
    while out and out[-1] is None:
        out.pop()
    return out


def sudoku(board):
    groups = list(board) + list(zip(*board))
    for i in range(0, 9, 3):
        for j in range(0, 9, 3):
            groups.append([board[i + r][j + c] for r in range(3) for c in range(3)])
    return all(len(set(row) - {"."}) == sum(x != "." for x in row) for row in groups)


def wildcard(text, pattern):
    reachable = {0}
    for p in pattern:
        if p == "*":
            reachable = (
                set(range(min(reachable), len(text) + 1)) if reachable else set()
            )
        else:
            reachable = {
                i + 1 for i in reachable if i < len(text) and p in ("?", text[i])
            }
    return len(text) in reachable


@cache
def scrambles(word):
    result = {word}
    for i in range(1, len(word)):
        for x, y in it.product(scrambles(word[:i]), scrambles(word[i:])):
            result.update((x + y, y + x))
    return result


def expected_value(n, args):
    a, *rest = args
    b = rest[0] if rest else None
    if n == 6:
        rows = [[] for _ in range(b)]
        pos, step = 0, 1
        for c in a:
            rows[pos].append(c)
            if b > 1:
                if pos == b - 1:
                    step = -1
                if pos == 0:
                    step = 1
                pos += step
        return "".join(map("".join, rows))
    if n == 7:
        v = int(str(abs(a))[::-1]) * (-1 if a < 0 else 1)
        return v if LOW <= v <= HIGH else 0
    if n == 8:
        m = re.match(r" *([+-]?[0-9]+)", a)
        return max(LOW, min(HIGH, int(m[1]))) if m else 0
    if n == 9:
        return str(a) == str(a)[::-1]
    if n == 10:
        return bool(re.fullmatch(b, a))
    if n == 12:
        return roman(a)
    if n == 13:
        return NUMERALS[a]
    if n == 14:
        return os.path.commonprefix(a)
    if n == 18:
        return sorted({tuple(sorted(t)) for t in it.combinations(a, 4) if sum(t) == b})
    if n == 28:
        return next(
            (i for i in range(len(a) - len(b) + 1) if a[i : i + len(b)] == b), -1
        )
    if n == 29:
        return min(HIGH, math.trunc(a / b))
    if n == 30:
        w = len(b[0])
        m = len(b) * w
        return [
            i
            for i in range(len(a) - m + 1)
            if Counter(a[j : j + w] for j in range(i, i + m, w)) == Counter(b)
        ]
    if n == 36:
        return sudoku(a)
    if n == 38:
        text = "1"
        for _ in range(a - 1):
            text = re.sub(r"(.)\1*", lambda m: str(len(m[0])) + m[0][0], text)
        return text
    if n == 40:
        return sorted(
            {
                tuple(sorted(group))
                for k in range(1, len(a) + 1)
                for group in it.combinations(a, k)
                if sum(group) == b
            }
        )
    if n == 43:
        return str(int(a) * int(b))
    if n == 44:
        return wildcard(a, b)
    if n == 47:
        return sorted(set(it.permutations(a)))
    if n == 50:
        return pow(a, b)
    if n == 52:
        return [1, 1, 0, 0, 2, 10, 4, 40, 92, 352][a]
    if n == 57:
        result = []
        for left, right in sorted(a + [b]):
            if result and left <= result[-1][1]:
                result[-1][1] = max(result[-1][1], right)
            else:
                result.append([left, right])
        return result
    if n == 58:
        return len(a.split()[-1])
    if n == 59:
        board = [[0] * a for _ in range(a)]
        r = c = dr = 0
        dc = 1
        for val in range(1, a * a + 1):
            board[r][c] = val
            if not (0 <= r + dr < a and 0 <= c + dc < a) or board[r + dr][c + dc]:
                dr, dc = dc, -dr
            r, c = r + dr, c + dc
        return board
    if n == 60:
        return "".join(next(it.islice(it.permutations("123456789"[:a]), b - 1, None)))
    if n == 63:

        @cache
        def paths(i, j):
            if i < 0 or j < 0 or a[i][j]:
                return 0
            if not i and not j:
                return 1
            return paths(i - 1, j) + paths(i, j - 1)

        return paths(len(a) - 1, len(a[0]) - 1)
    if n == 65:
        return (
            re.fullmatch(
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?", a
            )
            is not None
        )
    if n == 66:
        return list(map(int, str(int("".join(map(str, a))) + 1)))
    if n == 67:
        cells = []
        carry = 0
        for x, y in it.zip_longest(reversed(a), reversed(b), fillvalue="0"):
            carry, d = divmod(int(x) + int(y) + carry, 2)
            cells.append(str(d))
        if carry:
            cells.append("1")
        return "".join(cells[::-1])
    if n == 69:
        return math.isqrt(a)
    if n == 71:
        return posixpath.normpath("/" + a.lstrip("/"))
    if n == 77:
        return sorted(it.combinations(range(1, a + 1), b))
    if n == 81:
        return b in a
    if n == 85:
        best = 0
        for i in range(len(a)):
            for k in range(i + 1, len(a) + 1):
                for j in range(len(a[0])):
                    for m in range(j + 1, len(a[0]) + 1):
                        if all(
                            a[r][c] == "1" for r in range(i, k) for c in range(j, m)
                        ):
                            best = max(best, (k - i) * (m - j))
        return best
    if n == 87:
        return b in scrambles(a)
    if n == 90:
        return sorted(
            {tuple(sorted(s)) for i in range(len(a) + 1) for s in it.combinations(a, i)}
        )
    if n == 91:

        @cache
        def solve(text):
            if not text:
                return 1
            return sum(
                solve(text[i:])
                for i in [1, 2]
                if len(text) >= i
                and str(int(text[:i])) == text[:i]
                and 1 <= int(text[:i]) <= 26
            )

        return solve(a)
    if n == 93:
        result = []
        for i, j, k in it.combinations(range(1, len(a)), 3):
            seg = [a[:i], a[i:j], a[j:k], a[k:]]
            if all(int(v) <= 255 and str(int(v)) == v for v in seg):
                result.append(".".join(seg))
        return sorted(result)
    if n == 96:
        seq = [1]
        for m in range(1, a + 1):
            seq.append(sum(seq[j] * seq[m - j - 1] for j in range(m)))
        return seq[-1]
    if n == 97:
        c = args[2]
        if len(c) != len(a) + len(b):
            return False
        return any(
            "".join(c[i] for i in pick) == a
            and "".join(c[i] for i in range(len(c)) if i not in pick) == b
            for pick in it.combinations(range(len(c)), len(a))
        )
    raise ValueError("Missing check for " + str(n))


def check(t, n, fn, args, expected, public):
    a, *rest = args
    b = rest[0] if rest else None
    if n in (61, 82, 83, 86, 92):
        head, chain = linked(a)
        if n == 61:
            k = b % len(a) if a else 0
            want = chain[-k:] + chain[:-k]
        elif n == 82:
            want = [x for x in chain if a.count(x.val) == 1]
        elif n == 83:
            want = [x for i, x in enumerate(chain) if not i or x.val != a[i - 1]]
        elif n == 86:
            want = sorted(chain, key=lambda node: node.val >= b)
        else:
            i, j = b - 1, args[2]
            want = chain[:i] + chain[i:j][::-1] + chain[j:]
        got = collect(fn(head, *rest))
        t.assertEqual(got, want)
        if public:
            t.assertEqual([nd.val for nd in got], expected)
        return
    if n in (26, 27, 80):
        copy = a[:]
        size = fn(copy, *rest)
        if n == 27:
            want = sorted(x for x in a if x != b)
            t.assertEqual(sorted(copy[:size]), want)
        else:
            bound = 1 if n == 26 else 2
            want = [x for x, k in Counter(a).items() for _ in range(min(bound, k))]
            t.assertEqual(copy[:size], want)
        t.assertEqual(size, len(want))
        if public:
            t.assertEqual(size, expected)
        return
    if n == 16:
        got = fn(a[:], b)
        possible = [sum(x) for x in it.combinations(a, 3)]
        t.assertIn(got, possible)
        t.assertEqual(abs(got - b), min(abs(v - b) for v in possible))
        if public:
            t.assertEqual(got, expected)
        return
    if n == 37:
        grid = deepcopy(a)
        t.assertIsNone(fn(grid))
        t.assertTrue(sudoku(grid))
        for row, old in zip(grid, a):
            t.assertEqual(set(row), set("123456789"))
            t.assertTrue(all(x == y or y == "." for x, y in zip(row, old)))
        if public:
            t.assertEqual(grid, expected)
        return
    if n == 68:
        result = fn(a[:], b)
        t.assertEqual(" ".join(result).split(), a)
        count = 0
        for line in result:
            t.assertEqual(len(line), b)
            words = line.split()
            count += len(words)
            if count < len(a):
                t.assertGreater(len(" ".join(words + [a[count]])), b)
            if count == len(a) or len(words) == 1:
                t.assertEqual(line, " ".join(words).ljust(b))
            else:
                t.assertEqual(line, line.strip())
                gaps = list(map(len, re.findall(" +", line)))
                t.assertEqual(gaps, sorted(gaps, reverse=True))
                t.assertLessEqual(max(gaps) - min(gaps), 1)
        if public:
            t.assertEqual(result, expected)
        return
    if n == 88:
        nums = a[:]
        t.assertIsNone(fn(nums, *rest))
        t.assertEqual(nums, sorted(a[:b] + rest[1][: rest[2]]))
        if public:
            t.assertEqual(nums, expected)
        return
    if n == 89:
        seq = fn(a)
        t.assertEqual(seq[0], 0)
        t.assertEqual(len(seq), 1 << a)
        t.assertEqual(set(seq), set(range(1 << a)))
        t.assertTrue(all((x ^ y).bit_count() == 1 for x, y in zip(seq, seq[1:] + [0])))
        return
    if n == 95:
        result = fn(a)
        enc = {tuple(serialize(p)) for p in result}
        t.assertEqual(len(result), math.comb(2 * a, a) // (a + 1))
        t.assertEqual(len(enc), len(result))
        found = set()
        for root in result:
            order = nodes(root, "in")
            t.assertEqual([nd.val for nd in order], list(range(1, a + 1)))
            t.assertTrue(found.isdisjoint(order))
            found.update(order)
        if public:
            t.assertEqual(enc, {tuple(x) for x in expected})
        return
    if n == 99:
        root = tree(a)
        order = nodes(root, "in")
        values = sorted(x.val for x in order)
        before = {x: (x.left, x.right) for x in order}
        t.assertIsNone(fn(root))
        t.assertTrue(all((x.left, x.right) == pair for x, pair in before.items()))
        t.assertEqual([x.val for x in order], values)
        if public:
            t.assertEqual(serialize(root), expected)
        return
    if n == 100:
        result = fn(tree(a), tree(b))
        t.assertIs(result, serialize(tree(a)) == serialize(tree(b)))
        if public:
            t.assertIs(result, expected)
        return
    got = fn(*deepcopy(args))
    want = expected_value(n, args)
    if n == 50:
        t.assertTrue(math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-10))
        if public:
            t.assertTrue(math.isclose(got, expected, abs_tol=1e-5))
        return

    def normalize(v):
        if n in (18, 40, 90):
            return sorted(tuple(sorted(row)) for row in v)
        if n in (47, 77):
            return sorted(tuple(row) for row in v)
        if n in (30, 93):
            return sorted(v)
        return v

    if n in (9, 10, 36, 44, 65, 81, 87, 97):
        t.assertIs(type(got), bool)
    t.assertEqual(normalize(got), want)
    if public and expected is not None:
        t.assertEqual(normalize(got), normalize(expected))


def generate(n):
    rng = random.Random(81200 + n)

    def word(size, alphabet="abc"):
        return "".join(rng.choices(alphabet, k=size))

    def ints(k):
        return [rng.randint(-3, 3) for i in range(k)]

    if n in (12, 13):
        for token, val in NUMERALS.items():
            yield [token if n == 13 else val]
        return
    if n in (38, 52, 59, 89, 95, 96):
        for k in range(1, {38: 30, 52: 9, 59: 20, 89: 16, 95: 8, 96: 19}[n] + 1):
            yield [k]
        return
    if n == 7:
        for x in [
            LOW,
            HIGH,
            -1463847412,
            1463847412,
            1563847412,
            -2147483412,
            0,
            120,
            -10,
        ]:
            yield [x]
    if n == 8:
        for x in [
            "",
            " ",
            "+",
            "   -",
            " +-1",
            "0-1",
            "  -00123x4",
            "-2147483648",
            "2147483647",
            "-2147483649",
            "000000000000123",
            "9" * 200,
        ]:
            yield [x]
    if n == 29:
        for x, y in it.product(
            [LOW, LOW + 1, -7, -1, 0, 1, 7, HIGH], [LOW, -2, -1, 1, 2, HIGH]
        ):
            yield [x, y]
    if n == 43:
        for x, y in it.product(["0", "1", "10000", "100000000", "9" * 200], repeat=2):
            yield [x, y]
    if n == 50:
        for args in [
            [-1.0, LOW],
            [1.0, HIGH],
            [0.0, 77],
            [1.000001, 1000000],
            [-0.9999999968539456, -1669585506],
            [-0.9999999968539456, -1669585505],
            [1.000000002, HIGH],
            [-1.000000002, LOW],
            [2.0, LOW],
            [0.0, HIGH],
            [-1.00001, 65535],
            [-1.00001, 65536],
            [0.99999, -65535],
            [0.99999, -65536],
            [-2.0, -10],
        ]:
            yield args
    if n == 65:
        for k in range(1, 5):
            for item in it.product("10eE+-.a", repeat=k):
                yield ["".join(item)]
        return
    if n == 67:
        yield ["1" * 10000, "1"]
    if n == 69:
        for x in [0, 1, 2, 3, 8, 9, 10, 2**30 - 1, 46340**2, 46340**2 - 1, HIGH]:
            yield [x]
    if n == 91:
        for x in [
            "0",
            "00",
            "01",
            "10",
            "20",
            "100",
            "101",
            "301",
            "1111111111",
            "2" * 20,
        ]:
            yield [x]
    for trial in range(100 if n not in (37, 47, 60, 77, 87, 90, 97) else 32):
        k = rng.randrange(1, 12)
        a = ints(k)
        if n == 6:
            yield [word(k), rng.randrange(1, 15)]
        elif n in (7, 9):
            yield [rng.randint(LOW, HIGH) if trial % 2 else rng.randint(0, 10000)]
        elif n == 8:
            yield [
                " " * rng.randrange(4)
                + rng.choice(["", "-", "+", "+-"])
                + word(rng.randrange(19), "0123456789")
                + word(3, "abc 20-.")
            ]
        elif n == 10:
            pat = "".join(
                rng.choice("ab.") + rng.choice(["", "*"])
                for _ in range(rng.randint(1, 7))
            )
            yield [word(k, "ab"), pat]
        elif n == 14:
            pre = word(rng.randrange(4))
            yield [[pre + word(rng.randrange(5)) for _ in range(k)]]
        elif n in (16, 18):
            yield [ints(max(3, k)), rng.randint(-12, 12)]
        elif n in (26, 80, 82, 83):
            yield [sorted(a)]
        elif n == 27:
            yield [a if trial else [], rng.choice(a)]
        elif n == 28:
            yield [word(k), word(rng.randint(1, 6))]
        elif n == 29:
            yield [rng.randint(LOW, HIGH), rng.randrange(-500, 501) or 1]
        elif n == 30:
            width = rng.randint(1, 4)
            words = [word(width, "ab") for _ in range(rng.randint(1, 5))]
            yield [word(k, "ab") + ("".join(words) if trial % 2 else ""), words]
        elif n in (36, 37):
            board = [
                [str((r * 3 + r // 3 + c) % 9 + 1) for c in range(9)] for r in range(9)
            ]
            for i in rng.sample(range(81), rng.randint(0, 18)):
                board[i // 9][i % 9] = "."
            if n == 36 and trial % 2:
                board[0][0] = board[0][8] = "2"
            yield [board]
        elif n == 40:
            yield [rng.choices(range(1, 8), k=k), rng.randint(1, 15)]
        elif n == 43:
            yield [
                str(rng.randint(0, 10 ** rng.randint(1, 90))),
                str(rng.randint(0, 10 ** rng.randint(1, 90))),
            ]
        elif n == 44:
            yield [word(rng.randrange(8), "ab"), word(rng.randrange(9), "ab?*")]
        elif n == 47:
            yield [ints(rng.randint(1, 7))]
        elif n == 50:
            yield [rng.choice([-1, 1]) * rng.uniform(0.7, 1.4), rng.randint(-24, 24)]
        elif n == 57:
            items = sorted(rng.sample(range(80), 2 * rng.randrange(9)))
            yield [
                [items[j : j + 2] for j in range(0, len(items), 2)],
                sorted(rng.choices(range(80), k=2)),
            ]
        elif n == 58:
            yield [" " * k + word(8, "ab ") + word(k) + " " * rng.randrange(5)]
        elif n == 60:
            count = rng.randint(1, 7)
            yield [count, rng.randint(1, math.factorial(count))]
        elif n == 61:
            yield [a if trial else [], rng.randrange(2 * 10**9)]
        elif n == 63:
            cols = rng.randint(1, 8)
            yield [[rng.choices([0, 0, 0, 1], k=cols) for _ in range(k)]]
        elif n == 66:
            yield [list(map(int, str(rng.randrange(10**k)))) if trial % 2 else [9] * k]
        elif n == 67:
            yield [
                format(rng.getrandbits(k * 4), "b"),
                format(rng.getrandbits(k * 9), "b"),
            ]
        elif n == 68:
            w = rng.randint(1, 25)
            yield [[word(rng.randint(1, w)) for _ in range(k)], w]
        elif n == 69:
            yield [rng.randint(0, HIGH)]
        elif n == 71:
            yield [
                "/"
                + "/".join(
                    rng.choices(["", ".", "..", "...", "a", "b", "c.d", "x", ""], k=k)
                )
            ]
        elif n == 77:
            yield [k, rng.randint(1, k)]
        elif n == 81:
            a.sort()
            i = rng.randrange(k)
            yield [a[i:] + a[:i], rng.randrange(-5, 6)]
        elif n == 85:
            cols = rng.randint(1, 5)
            yield [[list(word(cols, "01")) for _ in range(rng.randint(1, 5))]]
        elif n == 86:
            yield [a if trial else [], rng.randrange(-4, 5)]
        elif n == 87:
            s = word(rng.randint(1, 6))
            yield [s, "".join(rng.sample(s, len(s))) if trial % 2 else word(len(s))]
        elif n == 88:
            x = sorted(a) if trial else []
            y = sorted(ints(rng.randint(0, 11))) if trial else [2]
            yield [x + [0] * len(y), len(x), y, len(y)]
        elif n == 90:
            yield [ints(rng.randint(1, 9))]
        elif n == 91:
            yield [word(k, "102345678912")]
        elif n == 92:
            yield [a, *sorted(rng.choices(range(1, k + 1), k=2))]
        elif n == 93:
            if trial % 2:
                yield ["".join(str(rng.randint(0, 255)) for _ in range(4))]
            else:
                yield [word(k, "0123456789")]
        elif n == 97:
            x, y = word(rng.randrange(6)), word(rng.randrange(6))
            z = word(len(x) + len(y)) if trial % 2 else x + y
            yield [x, y, z]
        elif n == 99:
            seq = rng.sample(range(-50, 51), max(2, k))
            root = TreeNode(seq[0])
            for x in seq[1:]:
                curr = root
                while True:
                    side = "left" if x < curr.val else "right"
                    child = getattr(curr, side)
                    if child is None:
                        setattr(curr, side, TreeNode(x))
                        break
                    curr = child
            x, y = rng.sample(nodes(root), 2)
            x.val, y.val = y.val, x.val
            yield [serialize(root)]
        elif n == 100:
            left = a if trial else []
            right = left.copy() if trial % 2 else ints(k)
            yield [left, right]
        else:
            raise ValueError(n)


class CoreTests(unittest.TestCase):
    pass


for number in sorted(EXPECTED):
    setattr(
        CoreTests,
        f"test_{number:04d}",
        lambda self, n=number: BATCH.run(self, n, check, generate),
    )


if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, EXPECTED)
