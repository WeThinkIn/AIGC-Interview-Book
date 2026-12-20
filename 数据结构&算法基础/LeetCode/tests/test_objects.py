"""Online judge adapters for objects, random choices and non-unique outputs."""

import json
import sys
import random
import math
import unittest
from copy import deepcopy
from collections import Counter, defaultdict, deque
from itertools import product, groupby
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from fractions import Fraction

from local_batch import Batch
from test_hot100 import tree, nodes, linked, collect, TreeNode, ListNode
from test_core import serialize
from test_lcr_a import random_bst, verify_struct


class Quad:
    def __init__(
        self,
        val,
        isLeaf,
        topLeft=None,
        topRight=None,
        bottomLeft=None,
        bottomRight=None,
    ):
        self.isLeaf, self.val = isLeaf, val
        self.topLeft, self.topRight = topLeft, topRight
        self.bottomLeft, self.bottomRight = bottomLeft, bottomRight

    def children(self):
        return [self.topLeft, self.topRight, self.bottomLeft, self.bottomRight]


class NestedInteger:
    def __init__(self, value=None):
        self.value = [] if value is None else value

    def add(self, item):
        self.value.append(item.value)


BATCH = Batch(
    "objects",
    dict(TreeNode=TreeNode, ListNode=ListNode, Node=Quad, NestedInteger=NestedInteger),
)
RAND = {381, 382, 384, 398, 470, 478, 497, 519, 710}


def check_random(t, n, fn, args):
    if n == 470:
        calls = args[0]
        r = random.Random(calls)
        with patch.dict(fn.__globals__, {"rand7": lambda: r.randint(1, 7)}):
            for _ in range(calls):
                t.assertIn(fn(), range(1, 11))
        if calls != 1:
            return
        # Enumerate every possible sequence of four draws, including unused suffixes.
        tally = Counter()
        for digits in product(range(1, 8), repeat=4):
            seq = iter(digits)
            with patch.dict(fn.__globals__, {"rand7": lambda: next(seq)}):
                try:
                    tally[fn()] += 1
                except StopIteration:
                    tally[None] += 1
        t.assertEqual(
            tally, Counter({k: 240 for k in range(1, 11)}) + Counter({None: 1})
        )
        return
    names, ps = args
    init = ps[0]
    obj = fn(linked(init[0])[0]) if n == 382 else fn(*init)
    if n == 381:
        pool = []
    elif n == 519:
        initial = set(product(range(init[0]), range(init[1])))
        pool = initial.copy()
    elif n == 497:
        pool = [
            (i, j)
            for x, y, u, v in init[0]
            for i in range(x, u + 1)
            for j in range(y, v + 1)
        ]
    elif n == 710:
        pool = set(range(init[0])) - set(init[1])
    for key, params in zip(names[1:], ps[1:]):
        method = getattr(obj, key)
        env = method.__globals__
        if n == 381 and key != "getRandom":
            x = params[0]
            if key == "insert":
                t.assertIs(method(x), x not in pool)
                pool.append(x)
            else:
                t.assertIs(method(x), x in pool)
                if x in pool:
                    pool.remove(x)
            continue
        if n in (381, 382, 398):
            if n == 382:
                pool = init[0]
            if n == 398:
                pool = [i for i, v in enumerate(init[0]) if v == params[0]]
            t.assertIn(method(*params), pool)
            for i in range(len(pool)):

                def select(seq):
                    t.assertCountEqual(seq, pool)
                    return seq[i]

                with patch.dict(env, {"choice": select}):
                    t.assertIn(method(*params), pool)
        elif n == 384:
            got = method()
            if key == "reset":
                t.assertEqual(got, init[0])
            else:
                t.assertCountEqual(got, init[0])

                def reverse(seq):
                    seq.reverse()

                with patch.dict(env, {"shuffle": reverse}):
                    t.assertEqual(method(), init[0][::-1])
            got.append(None)
            t.assertEqual(obj.reset(), init[0])
        elif n == 478:
            radius, x, y = init
            u, v = method()
            t.assertLessEqual(math.hypot(u - x, v - y), radius + 1e-8)
            for p, q in [(0, 0), (0.25, 0.25), (0.5, 0.64), (0.75, 0.81)]:
                seq = iter((p, q))
                with patch.dict(env, {"random": lambda: next(seq)}):
                    u, v = method()
                t.assertAlmostEqual(math.hypot(u - x, v - y) ** 2, radius * radius * q)
                t.assertAlmostEqual(
                    u, x + math.cos(math.tau * p) * radius * math.sqrt(q)
                )
                t.assertAlmostEqual(
                    v, y + math.sin(math.tau * p) * radius * math.sqrt(q)
                )
        elif n in (497, 519, 710):
            if key == "reset":
                obj.reset()
                pool = initial.copy()
                continue
            choices = []
            for i in range(len(pool)):

                def ticket(total):
                    t.assertEqual(total, len(pool))
                    return i

                with patch.dict(env, {"randrange": ticket}):
                    item = getattr(deepcopy(obj), key)()
                choices.append(item if n == 710 else tuple(item))
            t.assertCountEqual(choices, pool)
            sample = method()
            if n != 710:
                sample = tuple(sample)
            t.assertIn(sample, pool)
            if n == 519:
                pool.remove(sample)
        else:
            raise AssertionError(n)


def read_quad(data):
    root = Quad(bool(data[0][1]), bool(data[0][0]))
    q = deque([root])
    it = iter(data[1:])
    while q:
        node = q.popleft()
        for key in ("topLeft", "topRight", "bottomLeft", "bottomRight"):
            entry = next(it, None)
            if entry is not None:
                child = Quad(bool(entry[1]), bool(entry[0]))
                setattr(node, key, child)
                q.append(child)
    return root


def quad_height(node):
    return 0 if node.isLeaf else 1 + max(map(quad_height, node.children()))


def draw_quad(node, side):
    if node.isLeaf:
        assert all(x is None for x in node.children())
        return [[int(node.val)] * side for _ in range(side)]
    assert side > 1 and all(node.children())
    assert (
        not all(x.isLeaf for x in node.children())
        or len(set(x.val for x in node.children())) > 1
    )
    a, b, c, d = [draw_quad(child, side // 2) for child in node.children()]
    return [left + right for left, right in zip(a + c, b + d)]


def random_quad(r, h):
    if h <= 0 or r.random() < 0.33:
        return Quad(bool(r.randrange(2)), True)
    children = [random_quad(r, h - 1) for i in range(4)]
    if all(x.isLeaf and x.val == children[0].val for x in children):
        return children[0]
    return Quad(False, False, *children)


def nary(t, n, fn, a):
    if not a:
        t.assertEqual(fn(None), 0 if n == 559 else [])
        return 0 if n == 559 else []
    root = SimpleNamespace(val=a[0], children=[])
    active = [root]
    i = 2
    for nd in active:
        while i < len(a) and a[i] is not None:
            child = SimpleNamespace(val=a[i], children=[])
            active.append(child)
            nd.children.append(child)
            i += 1
        i += 1
    groups = defaultdict(list)
    pre = []
    post = []

    def visit(node, d):
        pre.append(node.val)
        groups[d].append(node.val)
        for x in node.children:
            visit(x, d + 1)
        post.append(node.val)

    visit(root, 0)
    want = {429: list(groups.values()), 559: len(groups), 589: pre, 590: post}[n]
    got = fn(root)
    t.assertEqual(got, want)
    return got


def linked_hash(t, n, fn, args):
    obj = fn()
    ref = set() if n == 705 else []
    names, ps = args
    for key, params in zip(names[1:], ps[1:]):
        got = getattr(obj, key)(*params)
        x = params[0]
        want = None
        if key == "contains":
            want = x in ref
        elif key == "add":
            ref.add(x)
        elif key == "remove":
            ref.discard(x)
        elif key == "get":
            want = ref[x] if 0 <= x < len(ref) else -1
        elif key == "addAtHead":
            ref.insert(0, x)
        elif key == "addAtTail":
            ref.append(x)
        elif key == "addAtIndex":
            if 0 <= x <= len(ref):
                ref.insert(x, params[1])
        elif key == "deleteAtIndex":
            if 0 <= x < len(ref):
                ref.pop(x)
        else:
            raise AssertionError(key)
        t.assertEqual(got, want)
        if n == 707:
            t.assertEqual([obj.get(i) for i in range(len(ref) + 1)], ref + [-1])


def support(pts):
    def border(p):
        for x, y in pts:
            if [x, y] == p:
                continue
            values = [(x - p[0]) * (v - p[1]) - (y - p[1]) * (u - p[0]) for u, v in pts]
            if min(values) >= 0 or max(values) <= 0:
                return True
        return len(pts) == 1

    return [p for p in pts if border(p)]


def connected(board):
    m, n = len(board), len(board[0])
    live = {(0, j) for j in range(n) if board[0][j]}
    q = list(live)
    for i, j in q:
        for x, y in ((i + 1, j), (i - 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= x < m and 0 <= y < n and board[x][y] and (x, y) not in live:
                live.add((x, y))
                q.append((x, y))
    return live


def account_groups(rows):
    unseen = set(range(len(rows)))
    groups = []
    while unseen:
        i = unseen.pop()
        name, *others = rows[i]
        addresses = set(others)
        changed = True
        while changed:
            changed = False
            for j in list(unseen):
                if addresses.intersection(rows[j][1:]):
                    addresses.update(rows[j][1:])
                    unseen.remove(j)
                    changed = True
        groups.append([name, *sorted(addresses)])
    return groups


def check(t, n, fn, args, expected, public):
    a, *rest = args
    if n in RAND:
        return check_random(t, n, fn, args)
    if n == 385:
        got = fn(a).value
        t.assertEqual(got, json.loads(a))
    elif n == 388:
        path = []
        longest = 0
        for line in a.splitlines():
            name = line.lstrip("\t")
            depth = len(line) - len(name)
            path[depth:] = [name]
            if "." in name:
                longest = max(longest, len("/".join(path)))
        got = fn(a)
        t.assertEqual(got, longest)
    elif n in (427, 558):
        if n == 427:
            grid = a
            got = fn(deepcopy(grid))
        else:
            x, y = map(read_quad, args) if public else args
            side = 1 << max(quad_height(x), quad_height(y))
            grid = [
                [u | v for u, v in zip(p, q)]
                for p, q in zip(draw_quad(x, side), draw_quad(y, side))
            ]
            got = fn(x, y)
        t.assertEqual(draw_quad(got, len(grid)), grid)
        if expected is not None:
            t.assertEqual(draw_quad(read_quad(expected), len(grid)), grid)
        return
    elif n in (429, 559, 589, 590):
        got = nary(t, n, fn, a)
    elif n == 449:
        return verify_struct(t, 48, fn, args, expected)
    elif n == 451:
        got = fn(a)
        t.assertEqual(Counter(got), Counter(a))
        blocks = [len(list(it)) for _, it in groupby(got)]
        t.assertEqual(blocks, sorted(Counter(a).values(), reverse=True))
        return
    elif n == 535:
        obj = fn()
        values = [a, a + "1", a, a + "2"]
        links = [obj.encode(url) for url in values]
        t.assertEqual([obj.decode(u) for u in links], values)
        got = obj.decode(links[0])
    elif n == 587:
        got = fn(deepcopy(a))
        t.assertCountEqual(got, support(a))
    elif n == 609:
        lookup = defaultdict(list)
        for line in a:
            folder, *names = line.split()
            for item in names:
                name, data = item.split("(")
                lookup[data[:-1]].append(folder + "/" + name)
        got = [sorted(row) for row in fn(a)]
        t.assertCountEqual(
            got, [sorted(row) for row in lookup.values() if len(row) > 1]
        )
        if expected is not None:
            expected = list(map(sorted, expected))
    elif n == 652:
        root = tree(a)
        data = nodes(root)
        counts = Counter(tuple(serialize(node)) for node in data)
        result = fn(root)
        t.assertTrue(set(result) <= set(data))
        got = [serialize(node) for node in result]
        t.assertCountEqual(got, [list(v) for v, c in counts.items() if c > 1])
    elif n == 690:
        people = [
            SimpleNamespace(id=i, importance=x, subordinates=subs) for i, x, subs in a
        ]

        def total(k):
            node = next(x for x in people if x.id == k)
            return node.importance + sum(map(total, node.subordinates))

        want = total(rest[0])
        got = fn(people, rest[0])
        t.assertEqual(got, want)
    elif n in (705, 707):
        return linked_hash(t, n, fn, args)
    elif n == 721:
        got = fn(deepcopy(a))
        t.assertCountEqual(got, account_groups(a))
    elif n == 725:
        head, chain = linked(a)
        k = rest[0]
        parts = [collect(part) for part in fn(head, k)]
        t.assertEqual(sum(parts, []), chain)
        t.assertEqual(len(parts), k)
        lengths = list(map(len, parts))
        t.assertEqual(sorted(lengths, reverse=True), lengths)
        t.assertLessEqual(max(lengths) - min(lengths), 1)
        got = [[v.val for v in row] for row in parts]
    elif n == 784:
        got = fn(a)
        for v in got:
            t.assertEqual(v.lower(), a.lower())
        t.assertEqual(len(set(got)), len(got))
        t.assertEqual(len(got), 1 << sum(v.isalpha() for v in a))
    elif n == 799:
        row, col = rest
        tower = defaultdict(Fraction)
        tower[0, 0] = Fraction(a)
        for i in range(row):
            for j in range(i + 1):
                if tower[i, j] > 1:
                    for k in (j, j + 1):
                        tower[i + 1, k] += (tower[i, j] - 1) / 2
        got = fn(*args)
        t.assertAlmostEqual(got, min(1, tower[row, col]))
    elif n == 803:
        got = fn(*deepcopy(args))
        out = []
        live = connected(a)
        for i, j in rest[0]:
            a[i][j] = 0
            following = connected(a)
            out.append(len(live - following - {(i, j)}))
            for x, y in live - following:
                a[x][y] = 0
            live = following
        t.assertEqual(got, out)
    elif n == 811:
        counts = Counter()
        for record in a:
            v, host = record.split()
            parts = host.split(".")
            while parts:
                counts[".".join(parts)] += int(v)
                parts.pop(0)
        got = fn(a)
        t.assertCountEqual(got, [f"{v} {k}" for k, v in counts.items()])
    else:
        raise AssertionError(n)
    if expected is not None:
        if n in (587, 609, 652, 721, 784, 811):
            t.assertCountEqual(got, expected)
        else:
            t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint
    if n == 470:
        for k in (4, 10, 50, 100, 5000):
            yield [k]
        return
    if n in (429, 559, 589, 590):
        yield [[]]
    if n == 705:
        yield [
            ["MyHashSet", "add", "contains", "remove", "contains"],
            [[], [1000000], [1000000], [1000000], [1000000]],
        ]
    if n == 385:
        for value in ("[]", "0", "-1000000", "[[],[[]],0,-6]"):
            yield [value]
    for _ in range(46):
        size = ri(1, 12)
        seq = r.choices(range(5), k=size)
        if n == 381:
            ops = ["RandomizedCollection"]
            ps = [[]]
            live = []
            for _ in range(65):
                op = r.choice(
                    ["insert", "insert", "remove", "remove"]
                    + (["getRandom"] if live else [])
                )
                x = ri(0, 4)
                if op == "insert":
                    live.append(x)
                elif op == "remove" and x in live:
                    live.remove(x)
                ops.append(op)
                ps.append([] if op == "getRandom" else [x])
            yield [ops, ps]
        elif n in (382, 384, 398):
            if n == 382:
                yield [["Solution"] + ["getRandom"] * 4, [[seq]] + [[]] * 4]
            elif n == 384:
                yield [
                    ["Solution", "shuffle", "reset", "shuffle"],
                    [[r.sample(range(40), size)], [], [], []],
                ]
            else:
                yield [["Solution"] + ["pick"] * size, [[seq]] + [[x] for x in seq]]
        elif n == 385:

            def group(depth):
                if depth == 0 or ri(0, 3) == 0:
                    return ri(-100000, 100000)
                return [group(depth - 1) for _ in range(ri(0, 4))]

            yield [json.dumps(group(5), separators=(",", ":"))]
        elif n == 388:
            rows = []

            def directory(level):
                for j in range(ri(1, 3)):
                    folder = level < 4 and ri(0, 2)
                    rows.append(
                        "\t" * level + "name " + str(j) + ("" if folder else ".txt")
                    )
                    if folder:
                        directory(level + 1)

            directory(0)
            yield ["\n".join(rows)]
        elif n == 427:
            m = 1 << ri(0, 4)
            yield [[r.choices([0, 1], k=m) for i in range(m)]]
        elif n in (429, 559, 589, 590):
            vals = [1, None]
            children = defaultdict(list)
            for i in range(1, size):
                children[r.randrange(i)].append(i)
            q = [0]
            for item in q:
                row = children[item]
                q.extend(row)
                vals.extend(v + 1 for v in row)
                vals.append(None)
            while vals[-1] is None:
                vals.pop()
            yield [vals]
        elif n == 449:
            yield [random_bst(r, size)]
        elif n == 451:
            yield ["".join(r.choices("aaAb1cDd", k=ri(1, 105)))]
        elif n == 478:
            yield [
                ["Solution"] + ["randPoint"] * 3,
                [[r.uniform(0.01, 10), ri(-20, 20), ri(-20, 20)], [], [], []],
            ]
        elif n == 497:
            rects = [[5 * i, 0, 5 * i + ri(1, 4), ri(1, 4)] for i in range(ri(1, 4))]
            yield [["Solution"] + ["pick"] * 3, [[rects], [], [], []]]
        elif n == 519:
            h, w = ri(1, 4), ri(1, 4)
            names = (
                ["Solution"] + ["flip"] * (h * w) + ["reset"] + ["flip"] * ri(1, h * w)
            )
            yield [names, [[h, w]] + [[]] * (len(names) - 1)]
        elif n == 535:
            yield ["https://example.org/" + str(ri(1, 100000))]
        elif n == 558:
            yield [random_quad(r, 3), random_quad(r, 3)]
        elif n == 587:
            yield [list(map(list, r.sample(list(product(range(8), repeat=2)), size)))]
        elif n == 609:
            yield [
                [
                    f"dir/{i} "
                    + " ".join(f"{j}.md({ri(0, 4)})" for j in range(ri(1, 4)))
                    for i in range(size)
                ]
            ]
        elif n == 652:
            yield [seq]
        elif n == 690:
            ids = r.sample(range(1, 100), size)
            rows = [[x, ri(-100, 100), []] for x in ids]
            for j in range(1, size):
                r.choice(rows[:j])[2].append(ids[j])
            r.shuffle(rows)
            yield [rows, r.choice(ids)]
        elif n in (705, 707):
            names = ["MyHashSet" if n == 705 else "MyLinkedList"]
            ps = [[]]
            for j in range(75):
                if n == 705:
                    names.append(r.choice(["add", "remove", "contains"]))
                    ps.append([ri(0, 12)])
                else:
                    name = r.choice(
                        ["get", "addAtHead", "addAtTail", "addAtIndex", "deleteAtIndex"]
                    )
                    names.append(name)
                    ps.append([ri(0, 16)] * (2 if name == "addAtIndex" else 1))
            yield [names, ps]
        elif n == 710:
            bound = ri(1, 40)
            yield [
                ["Solution", "pick", "pick"],
                [[bound, r.sample(range(bound), r.randrange(bound))], [], []],
            ]
        elif n == 721:
            yield [
                [
                    [
                        "person",
                        *[
                            str(x) + "@example.org"
                            for x in r.choices(range(11), k=ri(1, 4))
                        ],
                    ]
                    for i in range(size)
                ]
            ]
        elif n == 725:
            yield [seq, ri(1, 16)]
        elif n == 784:
            yield ["".join(r.choices("abXY12345", k=size))]
        elif n == 799:
            row = ri(0, 25)
            yield [ri(1, 5000), row, ri(0, row)]
        elif n == 803:
            h, w = ri(1, 6), ri(1, 6)
            hits = r.sample(list(product(range(h), range(w))), ri(1, h * w))
            yield [[r.choices([0, 1, 1], k=w) for i in range(h)], hits]
        elif n == 811:
            yield [
                [
                    str(ri(1, 100))
                    + " "
                    + r.choice(["abc.net", "mail.abc.net", "net.org", "n.mail.cn"])
                    for i in range(size)
                ]
            ]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        381,
        382,
        384,
        385,
        388,
        398,
        427,
        429,
        449,
        451,
        470,
        478,
        497,
        519,
        535,
        558,
        559,
        587,
        589,
        590,
        609,
        652,
        690,
        705,
        707,
        710,
        721,
        725,
        784,
        799,
        803,
        811,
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
