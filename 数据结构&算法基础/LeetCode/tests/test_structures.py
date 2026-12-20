"""Check structural identity, callbacks, unordered outputs and distributions."""

import math
import random
import re
import sys
import unittest
from collections import Counter
from copy import deepcopy
from itertools import product, groupby
from pathlib import Path
from unittest.mock import patch

from local_batch import Batch
from test_hot100 import ListNode, TreeNode, nodes, linked, collect, tree
from test_core import serialize
from test_lcr_a import verify_struct, random_bst, generate as lcr_a_gen
from test_lcr_b import check_tree, path_exists


class Node:
    def __init__(self, val=0, neighbors=None):
        self.val, self.neighbors, self.next = val, neighbors or [], None


class Iterator:
    def __init__(self, xs):
        self.xs = list(reversed(xs))

    def next(self):
        return self.xs.pop()

    def hasNext(self):
        return bool(self.xs)


class Nested:
    def __init__(self, x):
        self.x = x if isinstance(x, int) else list(map(Nested, x))

    def isInteger(self):
        return isinstance(self.x, int)

    def getInteger(self):
        return self.x if self.isInteger() else None

    def getList(self):
        return None if self.isInteger() else self.x


BATCH = Batch("structures", dict(Node=Node, TreeNode=TreeNode, ListNode=ListNode))
REUSE = {173: 55, 297: 48, 380: 30, 430: 28, 528: 71}


def test_levels(t, fn, vals):
    root = tree(vals)
    original = nodes(root)
    for nd in original:
        nd.next = None
    t.assertIs(fn(root), root)
    t.assertEqual(nodes(root), original)
    t.assertEqual(serialize(root), vals)
    level = [root] if root else []
    while level:
        for x, y in zip(level, level[1:] + [None]):
            t.assertIs(x.next, y)
        level = [child for node in level for child in (node.left, node.right) if child]


def test_copy(t, fn, edges):
    graph = [Node(i + 1) for i in range(len(edges))]
    for i, row in enumerate(edges):
        graph[i].neighbors = [graph[j - 1] for j in row]
    result = fn(graph[0] if graph else None)
    if not graph:
        t.assertIsNone(result)
        return
    t.assertEqual(result.val, 1)
    copies = {}
    stack = [result]
    while stack:
        current = stack.pop()
        t.assertNotIn(current, graph)
        if current.val in copies:
            t.assertIs(current, copies[current.val])
            continue
        copies[current.val] = current
        stack.extend(current.neighbors)
    t.assertEqual(set(copies), set(range(1, len(edges) + 1)))
    for i, row in enumerate(edges, 1):
        t.assertIsNot(copies[i].neighbors, graph[i - 1].neighbors)
        t.assertEqual([x.val for x in graph[i - 1].neighbors], row)
        t.assertCountEqual([x.val for x in copies[i].neighbors], row)


def all_values(expr):
    # Collapse each currently available operation; distinguish full tree shapes.
    tokens = re.findall(r"\d+|[-+*]", expr)
    states = {tuple(int(s) if s.isdigit() else s for s in tokens)}
    while len(next(iter(states))) > 1:
        states = {
            seq[:i] + ((seq[i], seq[i + 1], seq[i + 2]),) + seq[i + 3 :]
            for seq in states
            for i in range(0, len(seq) - 2, 2)
        }

    def value(node):
        if isinstance(node, int):
            return node
        x, y = value(node[0]), value(node[2])
        return {"+": x + y, "-": x - y, "*": x * y}[node[1]]

    return [value(s[0]) for s in states]


def expressions(s, goal):
    for signs in product(("", "-", "+", "*"), repeat=len(s) - 1):
        expr = s[0] + "".join(op + ch for op, ch in zip(signs, s[1:]))
        terms = expr.replace("-", "+-").split("+")
        groups = [v.split("*") for v in terms]
        if any(
            len(f.lstrip("-")) > 1 and f.lstrip("-").startswith("0")
            for term in groups
            for f in term
        ):
            continue
        if sum(math.prod(map(int, g)) for g in groups) == goal:
            yield expr


def measure(x, y, z):
    seen = {(0, 0)}
    queue = [(0, 0)]
    for a, b in queue:
        if a + b == z:
            return True
        ab = min(a, y - b)
        ba = min(x - a, b)
        for pair in (
            (x, b),
            (a, y),
            (0, b),
            (a, 0),
            (a - ab, b + ab),
            (a + ba, b - ba),
        ):
            if pair not in seen:
                seen.add(pair)
                queue.append(pair)
    return False


def iterator_checks(t, n, fn, args):
    a = args[0]
    if n == 341:

        def flat(data):
            for v in data:
                if isinstance(v, int):
                    yield v
                else:
                    yield from flat(v)

        values = list(flat(a))
        it = fn(list(map(Nested, a)))
        out = []
        for k, v in enumerate(values):
            if k % 2 == 0:
                t.assertIs(it.hasNext(), True)
                t.assertIs(it.hasNext(), True)
            out.append(it.next())
        t.assertIs(it.hasNext(), False)
        t.assertEqual(out, values)
        return out
    data = args[1][0][0][:]
    it = fn(Iterator(data))
    out = [None]
    for k in a[1:]:
        got = getattr(it, k)()
        if k == "hasNext":
            t.assertIs(got, bool(data))
        else:
            t.assertEqual(got, data[0] if k == "peek" else data.pop(0))
        out.append(got)
    return out


def check(t, n, fn, args, expected, public):
    a, *more = args
    if n in REUSE:
        return verify_struct(t, REUSE[n], fn, args, expected)
    if n in (116, 117):
        return test_levels(t, fn, a)
    if n == 133:
        return test_copy(t, fn, a)
    if n == 235:
        return check_tree(t, 193, fn, args)
    if n == 140:
        dictionary = set(more[0])
        words = []

        def search(i, path):
            if i == len(a):
                words.append(" ".join(path))
            for j in range(i + 1, len(a) + 1):
                if a[i:j] in dictionary:
                    search(j, path + [a[i:j]])

        search(0, [])
        got = fn(*args)
        t.assertCountEqual(got, words)
    elif n == 204:
        got = fn(a)
        t.assertEqual(
            got,
            sum(all(i % d for d in range(2, math.isqrt(i) + 1)) for i in range(2, a)),
        )
    elif n == 205:
        got = fn(*args)
        b = more[0]
        t.assertIs(got, all(a.index(x) == b.index(y) for x, y in zip(a, b)))
    elif n == 212:
        backup = deepcopy(a)
        got = fn(*args)
        t.assertEqual(a, backup)
        t.assertCountEqual(got, [w for w in more[0] if path_exists(a, w)])
    elif n == 237:
        head, chain = linked(a)
        i = a.index(more[0])
        fn(chain[i])
        got = [x.val for x in collect(head)]
        t.assertEqual(got, a[:i] + a[i + 1 :])
    elif n == 241:
        got = fn(a)
        t.assertCountEqual(got, all_values(a))
    elif n in (278, 374):
        correct = more[0]
        calls = []

        def query(x):
            calls.append(x)
            t.assertTrue(1 <= x <= a)
            t.assertLessEqual(len(calls), a.bit_length())
            return x >= correct if n == 278 else (correct > x) - (correct < x)

        key = "isBadVersion" if n == 278 else "guess"
        with patch.dict(fn.__globals__, {key: query}):
            got = fn(a)
        t.assertEqual(got, correct)
    elif n == 282:
        got = fn(*args)
        t.assertCountEqual(got, list(expressions(*args)))
    elif n in (284, 341):
        got = iterator_checks(t, n, fn, args)
    elif n == 350:
        got = fn(*args)
        t.assertCountEqual(got, (Counter(a) & Counter(more[0])).elements())
    elif n == 352:
        obj = fn()
        live = set()
        got = [None]
        for key, params in zip(a[1:], more[0][1:]):
            out = getattr(obj, key)(*params)
            if key == "addNum":
                live.add(params[0])
                t.assertIsNone(out)
            else:
                want = []
                for _, rows in groupby(
                    enumerate(sorted(live)), lambda row: row[0] - row[1]
                ):
                    ids = [v for i, v in rows]
                    want.append([ids[0], ids[-1]])
                t.assertEqual(out, want)
                if out:
                    out[0][0] = -1
                    out = obj.getIntervals()
                    t.assertEqual(out, want)
            got.append(out)
    elif n == 365:
        got = fn(*args)
        t.assertIs(got, measure(*args))
    else:
        raise AssertionError(n)
    if expected is not None:
        if n in [140, 212, 241, 282, 350]:
            t.assertCountEqual(got, expected)
        else:
            t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint
    if n in REUSE:
        yield from lcr_a_gen(f"LCR {REUSE[n]:03}")
        return
    if n == 365:
        for a, b in product(range(1, 11), repeat=2):
            for z in range(1, a + b + 3):
                yield [a, b, z]
        return
    if n in (278, 374):
        for bound in [1, 2, 3, 7, 8, 9, 2**31 - 1]:
            for v in {1, (bound + 1) // 2, bound}:
                yield [bound, v]
    if n == 282:
        yield ["000", 0]
        yield ["105", 5]
        yield ["101010", 10]
    if n == 341:
        yield [[[], [[], [0, [-1]]], []]]
    for _ in range(64):
        size = ri(2, 16)
        seq = r.sample(range(-100, 100), size)

        def word(m):
            return "".join(r.choices("abc", k=m))

        if n == 116:
            yield [list(range(1, 1 << ri(0, 6)))]
        elif n == 117:
            yield [random_bst(r, size)]
        elif n == 133:
            edges = [set() for _ in range(size)]
            for i in range(1, size):
                for j in {r.randrange(i)} | {k for k in range(i) if ri(0, 6) == 0}:
                    edges[i].add(j + 1)
                    edges[j].add(i + 1)
            yield [[sorted(row) for row in edges]]
        elif n == 140:
            yield [word(size), sorted({word(ri(1, 4)) for _ in range(15)})]
        elif n == 204:
            yield [ri(0, 3000)]
        elif n == 205:
            s = word(size)
            yield [
                s,
                word(size) if ri(0, 1) else s.translate(str.maketrans("abc", "bca")),
            ]
        elif n == 212:
            width = ri(1, 4)
            yield [
                [list(word(width)) for _ in range(ri(1, 4))],
                sorted({word(ri(1, 6)) for _ in range(15)}),
            ]
        elif n == 235:
            bst = random_bst(r, size)
            yield [bst, *r.sample([v for v in bst if v is not None], 2)]
        elif n == 237:
            yield [seq, r.choice(seq[:-1])]
        elif n == 241:
            yield [
                str(ri(0, 20))
                + "".join(r.choice("+-*") + str(ri(0, 20)) for _ in range(ri(0, 5)))
            ]
        elif n in (278, 374):
            top = ri(1, 2**31 - 1)
            yield [top, ri(1, top)]
        elif n == 282:
            yield ["".join(r.choices("01234", k=ri(1, 6))), ri(-10, 25)]
        elif n == 284:
            names = ["PeekingIterator"]
            for _ in seq:
                names += r.choices(["peek", "hasNext"], k=ri(0, 6)) + ["next"]
            names += ["hasNext"]
            yield [names, [[seq]] + [[]] * (len(names) - 1)]
        elif n == 341:
            yield [[[], seq[:4], [seq[0], [], [seq[1:], seq[-1]]], seq[4:]]]
        elif n == 350:
            yield [r.choices(range(6), k=size), r.choices(range(5), k=ri(1, 20))]
        elif n == 352:
            values = r.choices(range(20), k=40)
            yield [
                ["SummaryRanges"] + ["addNum", "getIntervals"] * len(values),
                [[]] + [x for v in values for x in ([v], [])],
            ]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        116,
        117,
        133,
        140,
        173,
        204,
        205,
        212,
        235,
        237,
        241,
        278,
        282,
        284,
        297,
        341,
        350,
        352,
        365,
        374,
        380,
        430,
        528,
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
