"""Check queues, monotonic searches, arithmetic, sweeps and tree outputs."""

import ast, itertools, math, operator, random, re, sys, unittest
from collections import Counter, deque
from copy import deepcopy
from functools import reduce
from itertools import combinations, product
from pathlib import Path

from local_batch import Batch
from test_hot100 import linked, collect, tree, ListNode, TreeNode
from test_lcr_a import random_bst

BATCH = Batch("third", dict(ListNode=ListNode, TreeNode=TreeNode))


def arithmetic(s):
    def val(t):
        if isinstance(t, ast.Constant):
            return t.value
        if isinstance(t, ast.UnaryOp):
            assert isinstance(t.op, ast.USub)
            return -val(t.operand)
        a, b = val(t.left), val(t.right)
        if isinstance(t.op, ast.Div):
            return math.trunc(a / b)
        return {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}[
            type(t.op)
        ](a, b)

    return val(ast.parse(s.strip(), mode="eval").body)


def english(s):
    if s == "Zero":
        return 0
    words = "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen".split()
    values = dict(zip(words, range(20)))
    values.update(
        zip(
            "Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split(),
            range(20, 100, 10),
        )
    )
    scales = {"Thousand": 1000, "Million": 1000000, "Billion": 1000000000}
    result, part = 0, 0
    for word in s.split(" "):
        assert word != "Zero"
        if word in scales:
            assert 0 < part < 1000
            result += part * scales[word]
            part = 0
        elif word == "Hundred":
            assert 0 < part < 10
            part *= 100
        else:
            part += values[word]
    return result + part


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n == 203:
        head, initial = linked(a)
        after = collect(fn(head, args[1]))
        t.assertEqual(after, [p for p in initial if p.val != args[1]])
        got = [p.val for p in after]
        want = [x for x in a if x != args[1]]
    elif n in (211, 225, 232):
        ops, values = args
        obj = fn()
        got = [None]
        want = [None]
        history = []
        for op, params in zip(ops[1:], values[1:], strict=True):
            got.append(getattr(obj, op)(*params))
            v = None
            if op in ("push", "addWord"):
                history.append(params[0])
            elif op == "search":
                v = any(re.fullmatch(params[0], word) is not None for word in history)
            elif op == "pop":
                v = history.pop(-1 if n == 225 else 0)
            elif op in ("top", "peek"):
                v = history[-1 if n == 225 else 0]
            elif op == "empty":
                v = not history
            else:
                raise AssertionError(op)
            want.append(v)
    elif n == 222:
        got = fn(tree(a))
        want = sum(x is not None for x in a)
    elif n == 257:
        root = tree(a)
        got = fn(root)
        q = deque([(root, str(root.val))])
        want = []
        while q:
            p, path = q.popleft()
            if not p.left and not p.right:
                want.append(path)
            for child in (p.left, p.right):
                if child:
                    q.append((child, path + "->" + str(child.val)))
    elif n == 289:
        got = deepcopy(a)
        t.assertIsNone(fn(got))
        want = deepcopy(a)
        for i, row in enumerate(a):
            for j, x in enumerate(row):
                cnt = sum(
                    a[i + y][j + z]
                    for y, z in product(range(-1, 2), repeat=2)
                    if (y or z) and 0 <= i + y < len(a) and 0 <= j + z < len(row)
                )
                want[i][j] = int(cnt == 3 or x and cnt == 2)
    else:
        got = fn(*deepcopy(args))
        if n == 201:
            b = args[1]
            want = (
                0
                if a == 0 or a.bit_length() != b.bit_length()
                else reduce(operator.and_, range(a, b + 1))
            )
        elif n == 202:
            seen = set()
            x = a
            while x not in seen:
                seen.add(x)
                x = sum(int(c) ** 2 for c in str(x))
            want = x == 1
        elif n == 214:
            want = min(
                (a[i:][::-1] + a for i in range(len(a) + 1) if a[:i] == a[:i][::-1]),
                key=len,
            )
        elif n == 216:
            want = [
                [i + 1 for i in range(9) if mask >> i & 1]
                for mask in range(512)
                if mask.bit_count() == a
            ]
            want = [row for row in want if sum(row) == args[1]]
        elif n in (217, 219):
            want = any(
                a[i] == a[j] and (n == 217 or j - i <= args[1])
                for i, j in combinations(range(len(a)), 2)
            )
        elif n == 218:
            want = []
            for x in sorted({x for l, r, h in a for x in (l, r)}):
                top = max((h for l, r, h in a if l <= x < r), default=0)
                if not want or top != want[-1][1]:
                    want.append([x, top])
        elif n == 221:
            m, k = len(a), len(a[0])
            want = max(
                [0]
                + [
                    s * s
                    for s in range(1, min(m, k) + 1)
                    for i in range(m - s + 1)
                    for j in range(k - s + 1)
                    if all(
                        a[y][x] == "1" for y in range(i, i + s) for x in range(j, j + s)
                    )
                ]
            )
        elif n == 223:

            def cells(l, b, r, h):
                return set(product(range(l, r), range(b, h)))

            want = len(cells(*args[:4]) | cells(*args[4:]))
        elif n in (224, 227):
            want = arithmetic(a)
        elif n == 228:
            want = []
            for k, group in itertools.groupby(enumerate(a), lambda p: p[1] - p[0]):
                values = [str(v) for i, v in group]
                want.append(
                    "->".join([values[0], values[-1]]) if len(values) > 1 else values[0]
                )
        elif n == 229:
            want = [x for x, c in Counter(a).items() if c > len(a) // 3]
        elif n == 231:
            want = any(1 << j == a for j in range(31))
        elif n == 258:
            want = a
            while want > 9:
                want = sum(map(int, str(want)))
        elif n == 260:
            want = [x for x, c in Counter(a).items() if c == 1]
        elif n == 263:
            want = a > 0 and (2 * 3 * 5) ** 31 % a == 0
        elif n == 268:
            want = next(iter(set(range(len(a) + 1)) - set(a)))
        elif n == 273:
            t.assertEqual(english(got), a)
            if expected is not None:
                t.assertEqual(got, expected)
            return
        elif n in (274, 275):
            want = max(i for i in range(len(a) + 1) if sum(x >= i for x in a) >= i)
        elif n == 290:
            words = args[1].split()
            want = len(a) == len(words) and all(
                (a[i] == a[j]) == (words[i] == words[j])
                for i, j in combinations(range(len(a)), 2)
            )
        elif n == 292:
            win = [False]
            for i in range(1, a + 1):
                win.append(any(not win[i - j] for j in range(1, min(i, 3) + 1)))
            want = win[-1]
        elif n == 299:
            rest = [(x, y) for x, y in zip(a, args[1]) if x != y]
            left = [x for x, y in rest]
            cows = 0
            for _, y in rest:
                if y in left:
                    cows += 1
                    left.remove(y)
            want = f"{len(a) - len(rest)}A{cows}B"
        else:
            raise AssertionError(n)
    normalize = sorted if n in (216, 229, 257, 260) else lambda x: x
    t.assertEqual(normalize(got), normalize(want))
    if expected is not None:
        t.assertEqual(normalize(got), normalize(expected))


def generate(n):
    r = random.Random(n)
    ri = r.randint
    if n == 224:
        for s in [
            "-(1-(-2+3))",
            "-(-(-42))",
            "1-(-3) -  4 ",
            " 0 - ( 1-( 5 - (1+ 9))) ",
        ]:
            yield [s]
    if n == 227:
        for s in [" 3-7/2  ", "5-3/2*3", "21/4/3", " 3 + 5*8/3-12/5 "]:
            yield [s]
    if n == 214:
        yield [""]
    if n == 260:
        yield [[-(2**31), 0, 1, 1]]
    if n == 273:
        for x in [0, 19, 20, 80, 101, 1000, 1001000, 1000000008, 2147483647]:
            yield [x]
    if n == 231:
        for j in range(31):
            for dx in (-1, 0, 1):
                yield [(1 << j) + dx]
    if n == 216:
        for k in range(2, 10):
            for s in range(1, 61):
                yield [k, s]
        return

    def word():
        return "".join(r.choices("abc", k=ri(1, 5)))

    def expression(d):
        if not d or ri(0, 3) == 0:
            return str(ri(0, 50))
        return (
            "(" + expression(d - 1) + r.choice(["+", " - "]) + expression(d - 1) + ")"
        )

    for i in range(100):
        k = ri(1, 30)
        if n == 201:
            a = ri(0, 2**31 - 1000)
            yield [a, a + ri(0, 998)]
        elif n == 202:
            yield [ri(1, 2**31 - 1)]
        elif n == 203:
            yield [[ri(1, 6) for _ in range(k)], ri(0, 6)]
        elif n in (211, 225, 232):
            ops = [{211: "WordDictionary", 225: "MyStack", 232: "MyQueue"}[n]]
            values = [[]]
            size = 0
            for j in range(50):
                if n == 211:
                    op = r.choice(["addWord", "search"])
                    w = word()
                    if op == "search":
                        w = "".join(ch if r.random() > 0.4 else "." for ch in w)
                    params = [w]
                else:
                    op = r.choice(
                        ["push", "push", "empty"]
                        + (["top" if n == 225 else "peek", "pop"] if size else [])
                    )
                    size += int(op == "push") - int(op == "pop")
                    params = [ri(1, 9)] if op == "push" else []
                ops.append(op)
                values.append(params)
            yield [ops, values]
        elif n == 214:
            yield ["".join(r.choices("abca", k=k))]
        elif n in (217, 219, 229):
            arr = [ri(-3, 3) for _ in range(k)]
            yield [arr, ri(0, k)] if n == 219 else [arr]
        elif n == 218:
            buildings = []
            for _ in range(k):
                x, y = sorted(r.sample(range(21), 2))
                buildings.append([x, y, ri(1, 11)])
            yield [sorted(buildings)]
        elif n in (221, 289):
            w, h = ri(1, 7), ri(1, 7)
            yield [[r.choices("01" if n == 221 else [0, 1], k=w) for j in range(h)]]
        elif n == 222:
            yield [list(range(i * 4))]
        elif n == 223:
            rects = []
            for _ in range(2):
                x, y = sorted(r.choices(range(-6, 7), k=2))
                u, v = sorted(r.choices(range(-7, 8), k=2))
                rects += [x, u, y, v]
            yield rects
        elif n == 224:
            yield [r.choice(["-", ""]) + expression(4)]
        elif n == 227:
            yield [
                str(ri(0, 30))
                + "".join(
                    r.choice([" + ", "-", "*", "/"]) + str(ri(1, 8))
                    for j in range(ri(1, 7))
                )
            ]
        elif n == 228:
            yield [sorted(r.sample(range(-14, 15), ri(0, 20)))]
        elif n in (231, 263):
            yield [ri(-500, 1000)]
        elif n == 257:
            yield [random_bst(r, k)]
        elif n in (258, 273):
            yield [ri(0, 2**31 - 1)]
        elif n == 260:
            vals = r.sample(range(-60, 61), k + 1)
            arr = vals + vals[2:]
            r.shuffle(arr)
            yield [arr]
        elif n == 268:
            yield [r.sample(range(k + 1), k)]
        elif n in (274, 275):
            arr = [ri(0, 2 * k) for _ in range(k)]
            yield [sorted(arr) if n == 275 else arr]
        elif n == 290:
            pattern = "".join(r.choices("abc", k=k))
            yield [
                pattern,
                " ".join(
                    list(pattern) if i % 3 == 0 else [word() for _ in range(k + i % 2)]
                ),
            ]
        elif n == 292:
            yield [i + 1]
        elif n == 299:
            yield ["".join(r.choices("0123456789", k=k)) for _ in range(2)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        201,
        202,
        203,
        211,
        214,
        216,
        217,
        218,
        219,
        221,
        222,
        223,
        224,
        225,
        227,
        228,
        229,
        231,
        232,
        257,
        258,
        260,
        263,
        268,
        273,
        274,
        275,
        289,
        290,
        292,
        299,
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
