"""Independent small-instance tests, with CN-specific template handling."""

import math
import random
import re
import statistics
import sys
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from functools import cache
from itertools import combinations, permutations, product
from pathlib import Path

from local_batch import Batch
from test_hot100 import TreeNode, ListNode, nodes, tree, linked, collect
from test_core import serialize
from test_lcr_a import random_bst, intersection

BATCH = Batch("lcr_b", dict(ListNode=ListNode, TreeNode=TreeNode, Node=ListNode))


def get_paths(root):
    paths = {}

    def traverse(node, path):
        if not node:
            return
        paths[node] = path + [node]
        traverse(node.left, paths[node])
        traverse(node.right, paths[node])

    traverse(root, [])
    return paths


def check_tree(t, k, fn, args):
    a, *more = args
    if k == 124:
        root = fn(*args)
        t.assertEqual([v.val for v in nodes(root)], a)
        t.assertEqual([v.val for v in nodes(root, "in")], more[0])
        return
    root = tree(a)
    paths = get_paths(root)
    if k == 143:

        def compare(x, y):
            if not y:
                return True
            return bool(
                x
                and x.val == y.val
                and compare(x.left, y.left)
                and compare(x.right, y.right)
            )

        other = tree(more[0])
        want = bool(other and any(compare(x, other) for x in paths))
        t.assertIs(fn(root, other), want)
    if k in (144, 145):

        def mirror(x):
            return TreeNode(x.val, mirror(x.right), mirror(x.left)) if x else None

        target = serialize(mirror(root))
        if k == 144:
            result = fn(root)
            t.assertEqual(serialize(result), target)
            t.assertCountEqual(nodes(result), paths.keys())
        else:
            t.assertIs(fn(root), serialize(root) == target)
    if k in (149, 150, 151, 175):
        values = defaultdict(list)
        for node, path in paths.items():
            values[len(path)].append(node.val)
        layer = list(values.values())
        if k == 149:
            want = sum(layer, [])
        elif k == 150:
            want = layer
        elif k == 151:
            want = [xs[::-1] if i % 2 else xs for i, xs in enumerate(layer)]
        else:
            want = len(layer)
        t.assertEqual(fn(root), want)
    if k == 153:
        goal = more[0]
        results = [
            [v.val for v in path]
            for node, path in paths.items()
            if not node.left and not node.right and sum(x.val for x in path) == goal
        ]
        t.assertCountEqual(fn(root, goal), results)
    if k == 155:
        ordered = nodes(root, "in")
        head = fn(root)
        if not root:
            t.assertIsNone(head)
            return
        t.assertIs(head, ordered[0])
        for i, node in enumerate(ordered):
            t.assertIs(node.left, ordered[i - 1])
            t.assertIs(node.right, ordered[(i + 1) % len(ordered)])
    if k == 156:
        data = fn().serialize(root)
        t.assertIsInstance(data, str)
        copy = fn().deserialize(data)
        t.assertEqual(serialize(copy), serialize(root))
        t.assertFalse(set(nodes(copy)) & set(paths))
    if k == 174:
        t.assertEqual(fn(root, more[0]), sorted(v.val for v in paths)[-more[0]])
    if k in (193, 194):
        by_value = {node.val: node for node in paths}
        p, q = (by_value[x] for x in more)
        lca = next(x for x in reversed(paths[p]) if x in paths[q])
        t.assertIs(fn(root, p, q), lca)


def check_list(t, k, fn, args):
    a, *rest = args
    if k == 171:
        return intersection(t, fn, args)
    if k == 154:
        head, items = linked([x[0] for x in a])
        for i, (_, j) in enumerate(a):
            items[i].random = None if j is None else items[j]
        copies = collect(fn(head))
        t.assertEqual(collect(head), items)
        t.assertFalse(set(items) & set(copies))
        t.assertEqual(len(copies), len(a))
        for order in (copies, items):
            for x, (value, j) in zip(order, a):
                t.assertEqual(x.val, value)
                t.assertIs(x.random, None if j is None else order[j])
        return
    head, items = linked(a)
    if k == 123:
        t.assertEqual(fn(head), a[::-1])
        t.assertEqual(collect(head), items)
    elif k == 140:
        t.assertIs(fn(head, rest[0]), items[-rest[0]])
    elif k == 141:
        t.assertEqual(collect(fn(head)), items[::-1])
    elif k == 142:
        other, more = linked(rest[0])
        result = collect(fn(head, other))
        t.assertCountEqual(result, items + more)
        t.assertEqual([x.val for x in result], sorted(a + rest[0]))


def sequence(t, k, fn, args, expected):
    names, params = args
    inst = fn(*params[0])
    model = []
    output = [None]
    for name, vals in zip(names[1:], params[1:], strict=True):
        if name in ("addNum", "appendTail", "add"):
            want = model.append(vals[0])
        elif name == "findMedian":
            want = statistics.median(model)
        elif name == "get_max":
            want = max(model, default=-1)
        elif name in ("deleteHead", "remove"):
            want = model.pop(0) if model else -1
        else:
            raise ValueError(name)
        actual = getattr(inst, name)(*vals)
        t.assertEqual(actual, want)
        output.append(actual)
    if expected is not None:
        t.assertEqual(output, expected)


def path_exists(board, text):
    h, w = len(board), len(board[0])
    frontier = {(i, j, frozenset()) for i in range(h) for j in range(w)}
    for k, ch in enumerate(text):
        nxt = set()
        for i, j, used in frontier:
            if board[i][j] != ch or (i, j) in used:
                continue
            if k + 1 == len(text):
                return True
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < h and 0 <= b < w:
                    nxt.add((a, b, used | {(i, j)}))
        frontier = nxt
    return False


def stack_possible(arr, out):
    @cache
    def rec(i, j, pending):
        if j == len(out):
            return True
        return (i < len(arr) and rec(i + 1, j, pending + (arr[i],))) or (
            bool(pending) and pending[-1] == out[j] and rec(i, j + 1, pending[:-1])
        )

    return rec(0, 0, ())


def postorder(arr):
    if not arr:
        return True
    root = arr[-1]
    pivot = next((i for i, x in enumerate(arr) if x > root), len(arr) - 1)
    return (
        all(x > root for x in arr[pivot:-1])
        and postorder(arr[:pivot])
        and postorder(arr[pivot:-1])
    )


def spiral(grid):
    grid = deepcopy(grid)
    answer = []
    while grid:
        answer.extend(grid.pop(0))
        grid = list(zip(*grid))[::-1]
    return answer


def ways_bamboo(x):
    best = [0, 1]
    for i in range(2, x + 1):
        best.append(max(j * max(best[i - j], i - j) for j in range(1, i)))
    return best[-1]


def check(t, n, fn, args, expected, public):
    k = int(n[-3:])
    if k in (124, 143, 144, 145, 149, 150, 151, 153, 155, 156, 174, 175, 193, 194):
        return check_tree(t, k, fn, args)
    if k in (123, 140, 141, 142, 154, 171):
        return check_list(t, k, fn, args)
    if k in (125, 160, 184):
        return sequence(t, k, fn, args, expected)
    a, *rest = args
    b = rest[0] if rest else None
    supplied = deepcopy(args)
    value = fn(*supplied)
    if k == 120:
        t.assertGreater(a.count(value), 1)
        return
    if k == 121:
        want = any(b in row for row in a)
    elif k == 122:
        want = "".join(" " if ch == "." else ch for ch in a)
    elif k == 127:
        want = sum(math.comb(a - j, j) for j in range(a // 2 + 1)) % 1000000007
    elif k == 128:
        want = min(a)
    elif k == 129:
        t.assertEqual(supplied, args)
        want = path_exists(a, b)
    elif k == 130:
        m, n2, limit = args
        left = [(0, 0)]
        seen = set()
        while left:
            i, j = left.pop()
            if (
                (i, j) in seen
                or i >= m
                or j >= n2
                or sum(map(int, str(i) + str(j))) > limit
            ):
                continue
            seen.add((i, j))
            left.extend([(i + 1, j), (i, j + 1)])
        want = len(seen)
    elif k in (131, 132):
        want = ways_bamboo(a) % (1000000007 if k == 132 else 1 << 60)
    elif k == 133:
        want = bin(a).count("1")
    elif k == 135:
        t.assertEqual(len(value), 10**a - 1)
        t.assertTrue(all(x == i for i, x in enumerate(value, 1)))
        return
    elif k == 137:
        want = re.fullmatch(b, a) is not None
    elif k == 138:
        want = (
            re.fullmatch(
                r" *[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[Ee][+-]?[0-9]+)? *", a
            )
            is not None
        )
    elif k == 139:
        t.assertCountEqual(value, a)
        t.assertEqual([x % 2 for x in value], sorted([x % 2 for x in a], reverse=True))
        return
    elif k == 146:
        want = spiral(a)
    elif k == 148:
        want = stack_possible(a, b)
    elif k == 152:
        want = postorder(a)
    elif k == 157:
        t.assertCountEqual(value, {"".join(x) for x in permutations(a)})
        return
    elif k == 159:
        t.assertCountEqual(value, sorted(a)[:b])
        return
    elif k == 161:
        want = max(sum(a[i:j]) for i, j in combinations(range(len(a) + 1), 2))
    elif k == 162:
        want = sum(str(i).count("1") for i in range(a + 1))
    elif k == 163:
        want = int(DIGITS[a])
    elif k == 164:
        want = min("".join(map(str, order)) for order in permutations(a))
    elif k == 165:
        s = str(a)

        def evaluate(i):
            if i == len(s):
                return 1
            return evaluate(i + 1) + (
                evaluate(i + 2)
                if i + 2 <= len(s) and 10 <= int(s[i : i + 2]) <= 25
                else 0
            )

        want = evaluate(0)
    elif k == 166:

        @cache
        def route(i, j):
            if i == len(a) or j == len(a[0]):
                return 0
            return a[i][j] + max(route(i + 1, j), route(i, j + 1))

        want = route(0, 0)
    elif k == 167:
        want = max(
            [0]
            + [
                j - i
                for i, j in combinations(range(len(a) + 1), 2)
                if len(set(a[i:j])) == j - i
            ]
        )
    elif k == 169:
        want = next((ch for ch in a if a.count(ch) == 1), " ")
    elif k == 170:
        want = sum(i > j for i, j in combinations(a, 2))
    elif k == 172:
        want = a.count(b)
    elif k == 173:
        want = next(x for x in range(len(a) + 1) if x not in a)
    elif k in (177, 178):
        rare = [i for i, v in Counter(a).items() if v == 1]
        if k == 177:
            t.assertCountEqual(value, rare)
            return
        want = rare[0]
    elif k == 180:
        want = []
        for left in range(1, a // 2 + 1):
            x = 0
            for right in range(left, a + 1):
                x += right
                if x == a and right > left:
                    want.append(list(range(left, right + 1)))
                if x >= a:
                    break
    elif k == 181:
        want = " ".join(re.findall(r"[^ ]+", a)[::-1])
    elif k == 182:
        want = "".join(a[(i + b) % len(a)] for i in range(len(a)))
    elif k == 183:
        want = [max(a[i : i + b]) for i in range(len(a) - b + 1)]
    elif k == 185:
        weights = Counter(map(sum, product(range(1, 7), repeat=a)))
        t.assertEqual(len(value), len(weights))
        for i, v in zip(sorted(weights), value):
            t.assertAlmostEqual(weights[i] / 6**a, v, places=12)
        return
    elif k == 186:
        real = [i for i in a if i]
        want = any(
            all(num in range(l, l + 5) for num in real) and len(set(real)) == len(real)
            for l in range(1, 10)
        )
    elif k == 187:
        live = list(range(a))
        i = 0
        while len(live) > 1:
            i = (i + b - 1) % len(live)
            live.pop(i)
        want = live[0]
    elif k == 188:
        want = max([0] + [y - x for x, y in combinations(a, 2)])
    elif k == 189:
        want = a * (a + 1) // 2
    elif k == 190:
        want = a + b
    elif k == 191:
        want = [math.prod(a[:i] + a[i + 1 :]) for i in range(len(a))]
    elif k == 192:
        match = re.match(r" *([+-]?[0-9]+)", a)
        want = min(2**31 - 1, max(-(2**31), int(match[1]))) if match else 0
    else:
        raise ValueError(k)
    if expected is not None:
        t.assertEqual(want, expected)
    t.assertEqual(value, want, msg=repr(args)[:180])


DIGITS = "".join(map(str, range(15000)))


def generate(n):
    k = int(n[-3:])
    rng = random.Random(n)
    ri = rng.randint

    def string(alphabet="abc", size=15):
        return "".join(rng.choices(alphabet, k=ri(0, size)))

    if k == 121:
        yield [[], 0]
        yield [[[]], 0]
    if k == 127:
        yield [0]
        yield [100]
    if k == 132:
        yield [1000]
    if k == 138:
        for x in [
            "+.5",
            " -.4e-7  ",
            "e1",
            "2e",
            "1.",
            "1.2.3",
            "  ",
            "+-2",
            "0e-4",
            "-01E+0",
            "23e+1.0",
            "-0",
            "9  0",
        ]:
            yield [x]
    if k == 146:
        yield [[]]
        yield [[[]]]
    if k == 163:
        for x in [0, 1, 9, 10, 11, 188, 189, 190, 191, 2889, 2890]:
            yield [x]
    if k == 188:
        yield [[]]
    if k == 190:
        yield [-(2**31), 0]
        yield [2**31 - 1, -(2**31)]
    if k == 192:
        for s in [
            "-2147483649",
            "+2147483648",
            "  000042",
            "-0",
            "-+2",
            "",
            "2147483647",
        ]:
            yield [s]
    if k == 185:
        for i in range(1, 7):
            yield [i]
        return
    if k == 135:
        for i in range(1, 5):
            yield [i]
        return
    for _ in range(70):
        size = ri(1, 13)
        a = rng.choices(range(-10, 16), k=size)
        if k == 120:
            values = rng.choices(range(size), k=size + 1)
            yield [values]
        elif k == 121:
            h, w = ri(1, 7), ri(0, 7)
            yield [[[i + j for j in range(w)] for i in range(h)], ri(0, h + w)]
        elif k == 122:
            yield [string("asdk..b")]
        elif k in (123, 139, 141):
            yield [[abs(x) for x in a]]
        elif k == 124:
            root = tree(random_bst(rng, size))
            yield [[x.val for x in nodes(root)], [x.val for x in nodes(root, "in")]]
        elif k in (125, 160, 184):
            cls, add, others = {
                125: ("CQueue", "appendTail", ["deleteHead"]),
                160: ("MedianFinder", "addNum", ["findMedian"]),
                184: ("Checkout", "add", ["remove", "get_max"]),
            }[k]
            ops = [add] + rng.choices(others + [add, add], k=28)
            yield [[cls] + ops, [[]] + [[ri(1, 15)] if op == add else [] for op in ops]]
        elif k == 127:
            yield [ri(0, 100)]
        elif k == 128:
            a.sort()
            p = ri(0, size - 1)
            yield [a[p:] + a[:p]]
        elif k == 129:
            h, w = ri(1, 4), ri(1, 4)
            yield [
                [rng.choices("ABC", k=w) for _ in range(h)],
                rng.choice("ABC") + string("ABC", 5),
            ]
        elif k == 130:
            yield [ri(1, 100), ri(1, 100), ri(0, 20)]
        elif k in (131, 132):
            yield [ri(2, 58 if k == 131 else 110)]
        elif k == 133:
            yield [ri(0, 2**32 - 1)]
        elif k == 137:
            yield [
                string("ab", 7),
                "".join(
                    rng.choice("ab.") + rng.choice(["", "*"]) for i in range(ri(0, 6))
                ),
            ]
        elif k == 138:
            yield [rng.choice("012+-.eE ") + string("0123. eE-+a")]
        elif k == 140:
            yield [a, ri(1, size)]
        elif k == 142:
            yield [sorted(a), sorted(a[1::2])]
        elif k == 143:
            root = tree(random_bst(rng, size))
            branch = deepcopy(rng.choice(nodes(root)))
            if ri(0, 1):
                branch.left = None
            if ri(0, 1):
                branch.val += 1000
            yield [serialize(root), serialize(branch)]
        elif k in (144, 145, 149, 150, 151, 153, 155, 156, 174, 175, 193, 194):
            values = random_bst(rng, size + 1)
            indices = [x for x in values if x is not None]
            if k == 153:
                root = tree(values)
                for v in nodes(root):
                    v.val = ri(-4, 5)
                yield [serialize(root), ri(-7, 8)]
            elif k == 174:
                yield [values, ri(1, len(indices))]
            elif k in (193, 194):
                if k == 194:
                    rng.shuffle(indices)
                    it = iter(indices)
                    values = [next(it) if x is not None else None for x in values]
                yield [values, *rng.sample(indices, 2)]
            else:
                yield [values if ri(0, 5) else []]
        elif k == 146:
            w = ri(1, 7)
            yield [[[ri(1, 70) for i in range(w)] for _ in range(ri(1, 7))]]
        elif k == 148:
            data = list(range(min(size, 8)))
            yield [data, rng.sample(data, len(data))]
        elif k == 152:
            yield [rng.sample(range(100), size)]
        elif k == 154:
            yield [[[num, rng.choice([None] + list(range(size)))] for num in a]]
        elif k == 157:
            yield [rng.choice("abc") + string("abcd", 6)]
        elif k == 159:
            yield [[abs(num) for num in a], ri(0, size)]
        elif k in (161, 170):
            yield [a]
        elif k == 162:
            yield [ri(0, 6000)]
        elif k == 163:
            yield [ri(1, len(DIGITS) - 1)]
        elif k == 164:
            yield [[abs(v) for v in a[:7]]]
        elif k == 165:
            yield [ri(0, 2**31 - 1)]
        elif k == 166:
            w = ri(1, 9)
            yield [[[ri(1, 12) for j in range(w)] for i in range(ri(1, 8))]]
        elif k == 167:
            yield [string("abcABcD$1")]
        elif k == 169:
            yield [string("abcdefgh")]
        elif k == 171:
            tail = rng.choices(range(1, 30), k=ri(0, 6))
            x, y = [abs(i) + 1 for i in a], [ri(1, 23) for j in range(ri(1, 7))]
            yield [tail[0] if tail else 0, x + tail, y + tail, len(x), len(y)]
        elif k == 172:
            yield [sorted(a), rng.choice(a + [92])]
        elif k == 173:
            values = list(range(size + 1))
            values.pop(ri(0, size))
            yield [values]
        elif k in (177, 178):
            src = rng.sample(range(1, 210), size + 2)
            values = src[:2] + src[2:] * 2 if k == 177 else src[:1] + src[1:] * 3
            rng.shuffle(values)
            yield [values]
        elif k == 180:
            yield [ri(1, 500)]
        elif k == 181:
            yield [string("abcde    ")]
        elif k == 182:
            msg = "ab" + string()
            yield [msg, ri(1, len(msg) - 1)]
        elif k == 183:
            yield [a, ri(1, size)]
        elif k == 186:
            yield [rng.choices([0] * 4 + list(range(1, 14)), k=5)]
        elif k == 187:
            yield [ri(1, 120), ri(1, 1000000)]
        elif k == 188:
            yield [[abs(x) for x in a]]
        elif k == 189:
            yield [ri(1, 10000)]
        elif k == 190:
            yield [ri(-(10**9), 10**9), ri(-(10**9), 10**9)]
        elif k == 191:
            yield [rng.choices(range(-3, 4), k=size)]
        elif k == 192:
            yield [
                rng.choice(["", "  ", "  +", "-", "  -", "a"])
                + string("012345678900+ .b", 25)
            ]
        else:
            raise ValueError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        "LCR 120",
        "LCR 121",
        "LCR 122",
        "LCR 123",
        "LCR 124",
        "LCR 125",
        "LCR 127",
        "LCR 128",
        "LCR 129",
        "LCR 130",
        "LCR 131",
        "LCR 132",
        "LCR 133",
        "LCR 135",
        "LCR 137",
        "LCR 138",
        "LCR 139",
        "LCR 140",
        "LCR 141",
        "LCR 142",
        "LCR 143",
        "LCR 144",
        "LCR 145",
        "LCR 146",
        "LCR 148",
        "LCR 149",
        "LCR 150",
        "LCR 151",
        "LCR 152",
        "LCR 153",
        "LCR 154",
        "LCR 155",
        "LCR 156",
        "LCR 157",
        "LCR 159",
        "LCR 160",
        "LCR 161",
        "LCR 162",
        "LCR 163",
        "LCR 164",
        "LCR 165",
        "LCR 166",
        "LCR 167",
        "LCR 169",
        "LCR 170",
        "LCR 171",
        "LCR 172",
        "LCR 173",
        "LCR 174",
        "LCR 175",
        "LCR 177",
        "LCR 178",
        "LCR 180",
        "LCR 181",
        "LCR 182",
        "LCR 183",
        "LCR 184",
        "LCR 185",
        "LCR 186",
        "LCR 187",
        "LCR 188",
        "LCR 189",
        "LCR 190",
        "LCR 191",
        "LCR 192",
        "LCR 193",
        "LCR 194",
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
