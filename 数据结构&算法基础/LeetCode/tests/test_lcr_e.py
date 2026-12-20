"""Independent tree, order-statistics, map and trie checks on CN examples."""

import sys, random, unittest
from copy import deepcopy
from itertools import combinations
from pathlib import Path

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode
from test_core import serialize
from test_lcr_a import random_bst

BATCH = Batch("lcr_e", dict(TreeNode=TreeNode))


def check(t, n, fn, args, expected, public):
    m = int(n[4:])
    a = args[0]
    if m in (44, 45, 47, 49, 52, 54, 56, 176):
        root = tree(a)
        data = nodes(root, "in")
        values = [x.val for x in data]
        if m in (44, 45):
            depth = {}

            def visit(p, d):
                if p:
                    depth.setdefault(d, []).append(p.val)
                    visit(p.left, d + 1)
                    visit(p.right, d + 1)

            visit(root, 0)
            want = (
                [max(row) for row in depth.values()]
                if m == 44
                else depth[max(depth)][0]
            )
            got = fn(root)
        elif m == 47:

            def prune(p):
                if not p or not any(q.val for q in nodes(p)):
                    return None
                return TreeNode(p.val, prune(p.left), prune(p.right))

            want = serialize(prune(root))
            got = serialize(fn(root))
        elif m == 49:

            def paths(node, s):
                if not node:
                    return 0
                key = s + str(node.val)
                if not node.left and not node.right:
                    return int(key)
                return paths(node.left, key) + paths(node.right, key)

            want = paths(root, "")
            got = fn(root)
        elif m == 52:
            start = fn(root)
            p = start
            for q in data:
                t.assertIs(p, q)
                t.assertIsNone(p.left)
                p = p.right
            t.assertIsNone(p)
            got = serialize(start)
            want = [v for x in sorted(values) for v in [x, None]][:-1]
        elif m == 54:
            other = tree(a)
            for node in nodes(other):
                node.val = sum(x for x in values if x >= node.val)
            want = serialize(other)
            got = serialize(fn(root))
        elif m == 56:
            want = any(x + y == args[1] for x, y in combinations(values, 2))
            got = fn(root, args[1])
        else:

            def h(p):
                return 1 + max(h(p.left), h(p.right)) if p else 0

            want = all(abs(h(v.left) - h(v.right)) <= 1 for v in data)
            got = fn(root)
    elif m in (59, 64, 66):
        values = args[1]
        obj = fn(*deepcopy(values[0]))
        got = [None]
        want = [None]
        latest = {}
        if m == 59:
            k, nums = deepcopy(values[0])
        for op, params in zip(a[1:], values[1:], strict=True):
            got.append(getattr(obj, op)(*deepcopy(params)))
            val = None
            if op == "add":
                nums.append(params[0])
                val = sorted(nums, reverse=True)[k - 1]
            elif op == "buildDict":
                words = params[0]
            elif op == "search":
                word = params[0]
                val = any(
                    len(x) == len(word) and sum(i != j for i, j in zip(x, word)) == 1
                    for x in words
                )
            elif op == "insert":
                latest[params[0]] = params[1]
            elif op == "sum":
                val = sum(v for k, v in latest.items() if k.startswith(params[0]))
            else:
                raise AssertionError(op)
            want.append(val)
    else:
        got = fn(*deepcopy(args))
        if m == 63:
            want = " ".join(
                min([x for x in a if word.startswith(x)] + [word], key=len)
                for word in args[1].split()
            )
        elif m == 65:
            want = sum(
                len(x) + 1
                for x in set(a)
                if all(x == y or not y.endswith(x) for y in a)
            )
        elif m == 67:
            want = max(x ^ y for x in a for y in a)
        elif m == 70:
            want = next(x for x in a if a.count(x) == 1)
        elif m == 75:
            arr = args[1]
            want = sorted(a, key=lambda x: (0, arr.index(x)) if x in arr else (1, x))
        else:
            raise AssertionError(n)
    t.assertEqual(got, want)
    if expected is not None:
        t.assertEqual(got, expected)


def generate(n):
    m = int(n[4:])
    r = random.Random(n)
    ri = r.randint

    def word():
        return "".join(r.choices("abc", k=ri(1, 6)))

    for i in range(90):
        k = ri(1, 35)
        if m in (44, 45, 47, 49, 52, 54, 56, 176):
            vals = random_bst(r, k)
            if m in (44, 45, 47, 49, 176):
                vals = [
                    (ri(0, 1) if m == 47 else ri(0, 9) if m == 49 else ri(-100, 100))
                    if x is not None
                    else None
                    for x in vals
                ]
            if m == 56:
                yield [vals, ri(2, 400)]
            else:
                yield [vals]
        elif m == 59:
            count = ri(1, 8)
            yield [
                ["KthLargest"] + ["add"] * k,
                [[count, [ri(-12, 12) for _ in range(ri(count - 1, 20))]]]
                + [[ri(-10, 10)] for _ in range(k)],
            ]
        elif m == 63:
            yield [[word() for _ in range(k)], " ".join(word() for _ in range(20))]
        elif m == 64:
            words = sorted({word() for _ in range(k)})
            yield [
                ["MagicDictionary", "buildDict"] + ["search"] * k,
                [[], [words]]
                + [[r.choice([r.choice(words), word()])] for _ in range(k)],
            ]
        elif m == 65:
            yield [[word() for _ in range(k)]]
        elif m == 66:
            ops = ["MapSum"]
            values = [[]]
            keys = [word() for _ in range(k)]
            for _ in range(30):
                x = r.choice(keys)
                if ri(0, 1):
                    ops.append("insert")
                    values.append([x, ri(1, 1000)])
                else:
                    ops.append("sum")
                    values.append([x[: ri(1, len(x))]])
            yield [ops, values]
        elif m == 67:
            yield [[ri(0, 2**31 - 1) for _ in range(k)]]
        elif m == 70:
            a = r.sample(range(1000), k)
            yield [sorted(a + a[1:])]
        elif m == 75:
            a = [ri(1, 12) for _ in range(k)]
            b = sorted(set(a))
            yield [a, r.sample(b, ri(1, len(b)))]
        else:
            raise AssertionError(m)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        "LCR 044",
        "LCR 045",
        "LCR 047",
        "LCR 049",
        "LCR 052",
        "LCR 054",
        "LCR 056",
        "LCR 059",
        "LCR 063",
        "LCR 064",
        "LCR 065",
        "LCR 066",
        "LCR 067",
        "LCR 070",
        "LCR 075",
        "LCR 176",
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
