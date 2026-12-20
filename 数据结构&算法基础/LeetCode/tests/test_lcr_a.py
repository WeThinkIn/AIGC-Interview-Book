"""Check CN review-track questions with explicit node identity and random-draw tests."""

import random
import unittest
import sys
from collections import Counter
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

from local_batch import Batch
from test_hot100 import TreeNode, ListNode, nodes, tree, linked, collect
from test_core import serialize


class Node:
    def __init__(self, val=0, next=None, prev=None, child=None):
        self.val, self.next, self.prev, self.child = val, next, prev, child


BATCH = Batch("lcr_a", dict(Node=Node, ListNode=ListNode, TreeNode=TreeNode))


def intersection(t, fn, args):
    val, x, y, ia, ib = args
    common, shared = linked(x[ia:])
    a, left = linked(x[:ia], common)
    b, right = linked(y[:ib], common)
    t.assertEqual(x[ia:], y[ib:])
    t.assertEqual(val, common.val if common else 0)
    t.assertIs(fn(a, b), common)
    t.assertEqual(collect(a), left + shared)
    t.assertEqual(collect(b), right + shared)


def random_draw(t, cls, names, params):
    instance = cls(*params[0])
    if names[0] == "Solution":
        weights = params[0][0]
        tickets = [i for i, c in enumerate(weights) for _ in range(c)]

        def draw(pos):
            def provider(upper):
                t.assertEqual(upper, len(tickets))
                return pos

            return provider

        for i, value in enumerate(tickets):
            with patch.dict(cls.pickIndex.__globals__, {"randrange": draw(i)}):
                t.assertEqual(instance.pickIndex(), value)
        for method in names[1:]:
            t.assertIn(getattr(instance, method)(), range(len(weights)))
        return
    live = set()
    for op, args in zip(names[1:], params[1:]):
        if op == "insert":
            t.assertIs(instance.insert(*args), args[0] not in live)
            live.add(args[0])
        elif op == "remove":
            t.assertIs(instance.remove(*args), args[0] in live)
            live.discard(args[0])
        else:
            t.assertIn(instance.getRandom(), live)
            for i in range(len(live)):

                def pick(values):
                    t.assertCountEqual(values, live)
                    return values[i]

                with patch.dict(cls.getRandom.__globals__, {"choice": pick}):
                    t.assertIn(instance.getRandom(), live)


def multilink(t, fn, vals):
    if not vals:
        t.assertIsNone(fn(None))
        return []
    start = 0
    old = []
    order = []
    while start < len(vals):
        skip = 0
        while vals[start] is None:
            skip += 1
            start += 1
        end = start
        while end < len(vals) and vals[end] is not None:
            end += 1
        group = [Node(x) for x in vals[start:end]]
        for a, b in zip(group, group[1:]):
            a.next = b
            b.prev = a
        if old:
            chosen = old[skip - 1]
            chosen.child = group[0]
            i = order.index(chosen) + 1
            order[i:i] = group
        else:
            order = group.copy()
        old = group
        start = end
    head = fn(order[0])
    for i, u in enumerate(order):
        t.assertIs(head, u)
        t.assertIs(head.child, None)
        t.assertIs(head.prev, order[i - 1] if i else None)
        head = head.next
    t.assertIsNone(head)
    return [v.val for v in order]


def verify_struct(t, k, fn, args, expected):
    a, *more = args
    if k == 22:
        head, chain = linked(a)
        pos = more[0]
        if pos != -1:
            chain[-1].next = chain[pos]
        t.assertIs(fn(head), chain[pos] if pos != -1 else None)
    elif k == 23:
        intersection(t, fn, args)
    elif k == 27:
        head, chain = linked(a)
        t.assertIs(fn(head), a == a[::-1])
        t.assertEqual(collect(head), chain)
    elif k == 28:
        ans = multilink(t, fn, a)
        if expected is not None:
            t.assertEqual(ans, expected)
    elif k == 29:
        group = [Node(x) for x in a]
        for x, y in zip(group, group[1:] + group[:1]):
            x.next = y
        start = fn(group[0] if a else None, *more)
        if group:
            t.assertIs(start, group[0])
        seen = []
        x = start
        for _ in range(len(a) + 1):
            seen.append(x)
            x = x.next
        t.assertIs(x, start)
        t.assertEqual(len(set(seen)), len(a) + 1)
        t.assertTrue(set(group) <= set(seen))
        t.assertCountEqual([x.val for x in seen], a + more)
        t.assertLessEqual(sum(x.val > x.next.val for x in seen), 1)
    elif k in (30, 71):
        random_draw(t, fn, *args)
    elif k == 48:
        root = tree(a)
        text = fn().serialize(root)
        t.assertIsInstance(text, str)
        after = fn().deserialize(text)
        t.assertEqual(serialize(after), serialize(root))
        t.assertFalse(set(nodes(after)) & set(nodes(root)))
    elif k == 53:
        root = tree(a)
        ordered = nodes(root, "in")
        i = next(i for i, x in enumerate(ordered) if x.val == more[0])
        t.assertIs(fn(root, ordered[i]), (ordered + [None])[i + 1])
    elif k in (43, 55, 58):
        params = more[0]
        out = [None]
        if k == 43:
            values = params[0][0].copy()
            original = tree(values)
            instance = fn(original)
        elif k == 55:
            root = tree(params[0][0])
            ordered = [node.val for node in nodes(root, "in")]
            instance = fn(root)
        else:
            booked = []
            instance = fn()
        for op, items in zip(a[1:], params[1:]):
            got = getattr(instance, op)(*items)
            if op == "insert":
                t.assertEqual(got, values[(len(values) - 1) // 2])
                values.append(items[0])
                t.assertEqual(serialize(original), values)
            elif op == "get_root":
                t.assertIs(got, original)
                got = serialize(got)
                t.assertEqual(got, values)
            elif op == "hasNext":
                t.assertIs(got, bool(ordered))
            elif op == "next":
                t.assertEqual(got, ordered.pop(0))
            elif op == "book":
                l, r = items
                good = not any(x < r and l < y for x, y in booked)
                t.assertIs(got, good)
                if good:
                    booked.append((l, r))
            out.append(got)
        if expected is not None:
            t.assertEqual(out, expected)


def check(t, n, fn, args, expected, public):
    k = int(n[4:])
    if k in (22, 23, 27, 28, 29, 30, 43, 48, 53, 55, 58, 71):
        return verify_struct(t, k, fn, args, expected)
    a, *rest = args
    b = rest[0] if rest else None
    answer = fn(*deepcopy(args))
    if k == 1:
        want = abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1)
        want = min((1 << 31) - 1, want)
    elif k == 4:
        want = next(i for i, c in Counter(a).items() if c == 1)
    elif k == 5:
        want = max(
            (len(x) * len(y) for x, y in combinations(a, 2) if not set(x) & set(y)),
            default=0,
        )
    elif k in (14, 15):
        text, part = (b, a) if k == 14 else (a, b)
        where = [
            i
            for i in range(len(text) - len(part) + 1)
            if sorted(text[i : i + len(part)]) == sorted(part)
        ]
        want = bool(where) if k == 14 else where
    elif k == 33:
        groups = {}
        for word in a:
            groups.setdefault(tuple(sorted(word)), []).append(word)
        t.assertCountEqual(
            [sorted(g) for g in answer], [sorted(y) for y in groups.values()]
        )
        return
    elif k == 39:
        want = max((j - i) * min(a[i:j]) for i, j in combinations(range(len(a) + 1), 2))
    elif k == 57:
        want = any(
            abs(a[i] - a[j]) <= rest[1] and j - i <= b
            for i, j in combinations(range(len(a)), 2)
        )
    elif k == 61:
        pairs = list(product(a, b))
        t.assertFalse(Counter(map(tuple, answer)) - Counter(pairs))
        t.assertEqual(sorted(map(sum, answer)), sorted(map(sum, pairs))[: rest[1]])
        if expected is not None:
            t.assertEqual(sorted(map(sum, answer)), sorted(map(sum, expected)))
        return
    elif k == 69:
        want = a.index(max(a))
    elif k == 73:
        want = next(
            v for v in range(1, max(a) + 1) if sum((x + v - 1) // v for x in a) <= b
        )
    elif k == 74:

        def points(parts):
            return {i for l, r in parts for i in range(2 * l, 2 * r + 1)}

        t.assertEqual(points(a), points(answer))
        t.assertTrue(all(r < s for (_, r), (s, _) in zip(answer, answer[1:])))
        return
    elif k in (79, 80, 81):
        if k == 79:
            want = [s for size in range(len(a) + 1) for s in combinations(a, size)]
        elif k == 80:
            want = list(combinations(range(1, a + 1), b))
        else:
            want = []

            def go(i, left, items):
                if i == len(a):
                    if not left:
                        want.append(items)
                    return
                for count in range(left // a[i] + 1):
                    go(i + 1, left - count * a[i], items + [a[i]] * count)

            go(0, b, [])
        t.assertCountEqual([sorted(x) for x in answer], [sorted(x) for x in want])
        return
    elif k == 87:
        want = []
        for i, j, k2 in combinations(range(1, len(a)), 3):
            pieces = [a[:i], a[i:j], a[j:k2], a[k2:]]
            if all(0 <= int(x) <= 255 and x == str(int(x)) for x in pieces):
                want.append(".".join(pieces))
        t.assertCountEqual(answer, want)
        return
    elif k == 88:

        def climb(i):
            return 0 if i >= len(a) else a[i] + min(climb(i + 1), climb(i + 2))

        want = min(climb(0), climb(1))
    elif k == 90:
        want = max(
            sum(a[j] for j in range(len(a)) if s >> j & 1)
            for s in range(1 << len(a))
            if not s & (s << 1) and not (len(a) > 1 and s & 1 and s >> (len(a) - 1))
        )
    elif k == 93:
        want = max(
            [0]
            + [
                size
                for size in range(3, len(a) + 1)
                for seq in combinations(a, size)
                if all(x + y == z for x, y, z in zip(seq, seq[1:], seq[2:]))
            ]
        )
    elif k == 103:
        valid = {0}
        for steps in range(b + 1):
            if b in valid:
                want = steps
                break
            valid = {x + y for x in valid for y in a if x + y <= b}
        else:
            want = -1
    else:
        raise ValueError(n)
    if expected is not None:
        t.assertEqual(want, expected)
    t.assertEqual(answer, want)


def random_bst(rng, n):
    vals = sorted(rng.sample(range(1, 201), n))

    def build(lst):
        if not lst:
            return None
        i = rng.randrange(len(lst))
        return TreeNode(lst[i], build(lst[:i]), build(lst[i + 1 :]))

    return serialize(build(vals))


def generate(n):
    k = int(n[4:])
    r = random.Random(n)
    ri = r.randint

    def text():
        return "".join(r.choices("abcde", k=ri(1, 15)))

    if k == 1:
        for x in [-(2**31), -1, 0, 1, 2**31 - 1]:
            for y in [-(2**31), -1, 1, 2, 2**31 - 1]:
                yield [x, y]
    if k == 81:
        yield [[1], 500]
    for _ in range(90):
        size = ri(1, 10)
        seq = r.choices(range(5), k=size)
        if k == 1:
            yield [ri(-(2**31), 2**31 - 1), ri(-(2**31), 2**31 - 1) or 1]
        elif k == 4:
            nums = r.sample(range(-120, 120), size)
            src = nums[:1] + nums[1:] * 3
            r.shuffle(src)
            yield [src]
        elif k == 5:
            yield [[text() for _ in range(size + 1)]]
        elif k in (14, 15):
            yield [text(), text()]
        elif k == 22:
            yield [seq, ri(-1, size - 1)]
        elif k == 23:
            shared = r.choices(range(1, 8), k=ri(0, 6))
            x, y = seq, r.choices(range(1, 8), k=ri(1, 8))
            yield [shared[0] if shared else 0, x + shared, y + shared, len(x), len(y)]
        elif k == 27:
            yield [seq + seq[::-1] if ri(0, 1) else seq]
        elif k == 28:
            yield [seq + [None] * ri(1, size) + seq[::-1] + [None] * ri(1, size) + seq]
        elif k == 29:
            seq.sort()
            i = r.randrange(size)
            yield [seq[i:] + seq[:i], ri(-1, 6)]
        elif k == 30:
            names = ["RandomizedSet"]
            params = [[]]
            live = set()
            for i in range(36):
                op = r.choice(["insert", "remove"] + (["getRandom"] if live else []))
                names.append(op)
                x = ri(0, 10)
                params.append([] if op == "getRandom" else [x])
                if op == "insert":
                    live.add(x)
                if op == "remove":
                    live.discard(x)
            yield [names, params]
        elif k == 33:
            yield [[text()[: ri(0, 6)] for _ in range(size)]]
        elif k == 39:
            yield [seq]
        elif k == 43:
            yield [
                ["CBTInserter"] + ["insert"] * size + ["get_root"],
                [[seq]] + [[x] for x in seq] + [[]],
            ]
        elif k == 48:
            yield [random_bst(r, size)]
        elif k == 53:
            bst = random_bst(r, size)
            yield [bst, r.choice([x for x in bst if x is not None])]
        elif k == 55:
            yield [
                ["BSTIterator"] + ["hasNext", "next"] * size + ["hasNext"],
                [[random_bst(r, size)]] + [[]] * (2 * size + 1),
            ]
        elif k == 57:
            yield [r.choices(range(-15, 15), k=size + 1), ri(0, size + 2), ri(0, 6)]
        elif k == 58:
            yield [
                ["MyCalendar"] + ["book"] * 40,
                [[]] + [sorted(r.sample(range(60), 2)) for i in range(40)],
            ]
        elif k == 61:
            yield [sorted(seq), sorted(r.choices(range(-7, 8), k=ri(1, 8))), ri(1, 40)]
        elif k == 69:
            yield [
                sorted(r.sample(range(99), size))
                + [100]
                + sorted(r.sample(range(99), ri(1, 10)), reverse=True)
            ]
        elif k == 71:
            yield [["Solution", "pickIndex"], [[[x + 1 for x in seq]], []]]
        elif k == 73:
            yield [[ri(1, 40) for _ in range(size)], ri(size, 35)]
        elif k == 74:
            yield [[sorted(r.choices(range(35), k=2)) for _ in range(size)]]
        elif k == 79:
            yield [r.sample(range(-10, 10), size)]
        elif k == 80:
            yield [size, ri(1, size)]
        elif k == 81:
            yield [r.sample(range(1, 15), ri(1, 6)), ri(1, 26)]
        elif k == 87:
            yield ["".join(r.choices("0123456789", k=ri(1, 16)))]
        elif k in (88, 90):
            yield [seq + [ri(0, 9)]]
        elif k == 93:
            yield [sorted(r.sample(range(1, 30), ri(3, 11)))]
        elif k == 103:
            yield [r.sample(range(1, 18), size), ri(0, 40)]
        else:
            raise ValueError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        "LCR 001",
        "LCR 004",
        "LCR 005",
        "LCR 014",
        "LCR 015",
        "LCR 022",
        "LCR 023",
        "LCR 027",
        "LCR 028",
        "LCR 029",
        "LCR 030",
        "LCR 033",
        "LCR 039",
        "LCR 043",
        "LCR 048",
        "LCR 053",
        "LCR 055",
        "LCR 057",
        "LCR 058",
        "LCR 061",
        "LCR 069",
        "LCR 071",
        "LCR 073",
        "LCR 074",
        "LCR 079",
        "LCR 080",
        "LCR 081",
        "LCR 087",
        "LCR 088",
        "LCR 090",
        "LCR 093",
        "LCR 103",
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
