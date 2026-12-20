"""Local differential tests. All executable code is from staged solution files."""

import functools
import hashlib
import json
import math
import pathlib
import random
import re
import runpy
import statistics
import unittest
from collections import Counter, defaultdict, deque
from copy import deepcopy
from itertools import combinations, permutations, product

BASE = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = (BASE / "tests/hot100_inputs.json").is_file()
INDEX = "tests/hot100_inputs.json" if PACKAGE else "reports/python3_hot100.json"
ROWS = {
    int(q["question_id"]): q
    for q in json.loads((BASE / INDEX).read_text())["questions"]
}


def solution_path(n):
    q = ROWS[n]
    if PACKAGE:
        return BASE / "problems" / f"{n:04d}-{q['slug']}" / "solution.py"
    return BASE / "staged/python3" / q["python_solution"]


STATS = {}
SPECIAL = {146: "LRUCache", 155: "MinStack", 208: "Trie", 295: "MedianFinder"}
LINKED = {2, 19, 21, 23, 24, 25, 138, 141, 142, 148, 160, 206, 234}
TREES = {94, 98, 101, 102, 104, 105, 108, 114, 124, 199, 226, 230, 236, 437, 543}


class ListNode:
    def __init__(self, val=0, next=None, random=None):
        self.val, self.next, self.random = val, next, random


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right


def linked(values, tail=None):
    nodes = [ListNode(x) for x in values]
    for a, b in zip(nodes, nodes[1:]):
        a.next = b
    if nodes:
        nodes[-1].next = tail
    return nodes[0] if nodes else tail, nodes


def collect(head):
    nodes, seen = [], set()
    while head:
        if head in seen:
            raise AssertionError("unexpected cycle")
        seen.add(head)
        nodes.append(head)
        head = head.next
    return nodes


def check_list(t, n, method, args):
    a, *rest = args
    if n == 160:
        val, x, y, i, j = args
        common, _ = linked(x[i:])
        head1, _ = linked(x[:i], common)
        head2, _ = linked(y[:j], common)
        t.assertIs(method(head1, head2), common)
        return
    if n == 138:
        head, nodes = linked([x for x, _ in a])
        for node, (_, idx) in zip(nodes, a):
            node.random = nodes[idx] if idx is not None else None
        copy = collect(method(head))
        t.assertFalse(set(copy) & set(nodes))
        t.assertEqual(collect(head), nodes)
        for group in (nodes, copy):
            t.assertEqual(len(group), len(a))
            for node, (val, idx) in zip(group, a):
                t.assertEqual(node.val, val)
                t.assertIs(node.random, group[idx] if idx is not None else None)
        return
    if n == 23:
        chains = [linked(xs) for xs in a]
        result = collect(method([head for head, nodes in chains]))
        t.assertCountEqual(result, [nd for _, nodes in chains for nd in nodes])
        t.assertEqual([nd.val for nd in result], sorted(sum(a, [])))
        return
    head, nodes = linked(a)
    if n in (141, 142):
        target = nodes[rest[0]] if rest[0] != -1 else None
        if nodes:
            nodes[-1].next = target
        t.assertIs(method(head), target if n == 142 else target is not None)
    elif n == 234:
        t.assertIs(method(head), a == a[::-1])
        t.assertEqual(collect(head), nodes)
    elif n == 2:
        b = rest[0]
        to_num = lambda xs: int("".join(map(str, reversed(xs))))
        expected = list(map(int, str(to_num(a) + to_num(b))[::-1]))
        t.assertEqual(
            [node.val for node in collect(method(head, linked(b)[0]))], expected
        )
    elif n == 21:
        other, more = linked(rest[0])
        result = collect(method(head, other))
        t.assertCountEqual(result, nodes + more)
        t.assertEqual([x.val for x in result], sorted(a + rest[0]))
    else:
        if n == 19:
            expected = [v for i, v in enumerate(nodes) if i != len(a) - rest[0]]
        elif n == 206:
            expected = nodes[::-1]
        elif n in (24, 25):
            k = 2 if n == 24 else rest[0]
            expected = []
            for i in range(0, len(a), k):
                part = nodes[i : i + k]
                expected += part[::-1] if len(part) == k else part
        else:
            expected = sorted(nodes, key=lambda x: x.val)
        actual = collect(method(head, *rest))
        t.assertEqual(actual, expected)
        t.assertEqual([v.val for v in nodes], a)


def tree(values):
    if not values or values[0] is None:
        return None
    data = iter(values)
    first = TreeNode(next(data))
    queue = deque([first])
    while queue:
        node = queue.popleft()
        for side in ("left", "right"):
            v = next(data, None)
            if v is not None:
                child = TreeNode(v)
                setattr(node, side, child)
                queue.append(child)
    return first


def nodes(root, kind="pre"):
    if not root:
        return []
    a, b = nodes(root.left, kind), nodes(root.right, kind)
    return a + [root] + b if kind == "in" else [root] + a + b


def check_tree(t, n, method, args):
    vals = args[0]
    if n in (105, 108):
        root = method(*deepcopy(args))
        t.assertEqual([p.val for p in nodes(root, "in")], args[-1])
        if n == 105:
            t.assertEqual([p.val for p in nodes(root)], vals)
        else:

            def height(p):
                if not p:
                    return 0
                a, b = height(p.left), height(p.right)
                t.assertLessEqual(abs(a - b), 1)
                return 1 + max(a, b)

            height(root)
        return
    root = tree(vals)
    order = nodes(root)
    inorder = [node.val for node in nodes(root, "in")]
    edges = {p: (p.left, p.right) for p in order}
    ancestors = {root: None} if root else {}
    levels = defaultdict(list)
    for p in order:
        for c in edges[p]:
            if c:
                ancestors[c] = p
        depth = 0
        node = p
        while ancestors[node]:
            depth += 1
            node = ancestors[node]
        levels[depth].append(p.val)
    if n == 226:
        t.assertIs(method(root), root)
        for p, (left, right) in edges.items():
            t.assertEqual((p.left, p.right), (right, left))
        return
    if n == 114:
        t.assertIsNone(method(root))
        for p in order:
            t.assertIs(root, p)
            t.assertIsNone(root.left)
            root = root.right
        t.assertIsNone(root)
        return
    if n == 236:
        p, q = (next(nd for nd in order if nd.val == value) for value in args[1:])
        branch = set()
        x = p
        while x:
            branch.add(x)
            x = ancestors[x]
        x = q
        while x not in branch:
            x = ancestors[x]
        t.assertIs(method(root, p, q), x)
        return
    if n in (543, 124):
        best = float("-inf")
        for start in order:
            stack = [(start, None, 0)]
            while stack:
                cur, prev, cost = stack.pop()
                cost += cur.val if n == 124 else 1
                best = max(best, cost)
                for neighbor in (cur.left, cur.right, ancestors[cur]):
                    if neighbor and neighbor is not prev:
                        stack.append((neighbor, cur, cost))
        expected = best if n == 124 else best - 1
    elif n == 437:
        expected = 0
        for x in order:
            total = 0
            while x:
                total += x.val
                expected += int(total == args[1])
                x = ancestors[x]
    elif n == 101:

        def structure(x, mirror=False):
            if not x:
                return None
            a, b = (x.right, x.left) if mirror else (x.left, x.right)
            return x.val, structure(a, mirror), structure(b, mirror)

        expected = structure(root) == structure(root, True)
    elif n == 98:
        expected = inorder == sorted(set(inorder))
    elif n == 94:
        expected = inorder
    elif n == 102:
        expected = list(levels.values())
    elif n == 104:
        expected = len(levels)
    elif n == 199:
        expected = [level[-1] for level in levels.values()]
    elif n == 230:
        expected = sorted(inorder)[args[1] - 1]
    else:
        raise ValueError(n)
    t.assertEqual(method(root, *args[1:]), expected)
    t.assertEqual({p: (p.left, p.right) for p in order}, edges)


def check_design(t, n, cls, args):
    ops, values = args
    t.assertEqual(ops[0], SPECIAL[n])
    obj = cls(*values[0])
    seen, arr = {}, []
    for op, params in zip(ops[1:], values[1:]):
        expected = None
        if n == 146:
            key = params[0]
            if op == "put":
                seen[key] = params[1]
            else:
                expected = seen.get(key, -1)
            if key in seen:
                if key in arr:
                    arr.remove(key)
                arr.append(key)
                if len(arr) > values[0][0]:
                    del seen[arr.pop(0)]
        elif n == 155:
            if op == "push":
                arr.append(params[0])
            elif op == "pop":
                arr.pop()
            elif op == "top":
                expected = arr[-1]
            else:
                expected = min(arr)
        elif n == 295:
            if op == "addNum":
                arr.append(params[0])
            else:
                expected = statistics.median(arr)
        else:
            if op == "insert":
                arr.append(params[0])
            elif op == "search":
                expected = params[0] in arr
            else:
                expected = any(word.startswith(params[0]) for word in arr)
        t.assertEqual(getattr(obj, op)(*params), expected, (op, params))


def pieces(a):
    return (a[i:j] for i in range(len(a)) for j in range(i + 1, len(a) + 1))


def valid(s):
    while "()" in s or "[]" in s or "{}" in s:
        s = s.replace("()", "").replace("[]", "").replace("{}", "")
    return not s


def components(grid):
    remain = {
        (i, j) for i, row in enumerate(grid) for j, v in enumerate(row) if v == "1"
    }
    count = 0
    while remain:
        count += 1
        items = [remain.pop()]
        for i, j in items:
            for x in ((i, j + 1), (i, j - 1), (i + 1, j), (i - 1, j)):
                if x in remain:
                    remain.remove(x)
                    items.append(x)
    return count


def reachability(n, edges):
    deps = [set() for _ in range(n)]
    for a, b in edges:
        deps[a].add(b)
    while any(deps):
        free = {i for i, p in enumerate(deps) if not p}
        reduced = [p - free for p in deps]
        if reduced == deps:
            return False
        deps = reduced
    return True


def oranges(grid):
    fresh = {(i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x == 1}
    rotten = {(i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x == 2}
    step = 0
    while fresh:
        change = {
            (i, j)
            for i, j in fresh
            if any(
                p in rotten for p in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            )
        }
        if not change:
            return -1
        step += 1
        rotten.update(change)
        fresh -= change
    return step


def normal(items):
    return sorted(tuple(sorted(item)) for item in items)


def check_values(t, n, method, args):
    a, *rest = args
    b = rest[0] if rest else None
    inputs = deepcopy(args)
    got = method(*inputs)
    if n in (283, 189, 73, 48, 75, 31):
        t.assertIsNone(got)
        got = inputs[0]
    if n == 1:
        t.assertIn(
            sorted(got),
            [[i, j] for i, j in combinations(range(len(a)), 2) if a[i] + a[j] == b],
        )
        return
    if n == 49:
        groups = defaultdict(list)
        for s in a:
            groups[tuple(sorted(s))].append(s)
        got, expected = normal(got), normal(groups.values())
    elif n == 128:
        expected = length = 0
        previous = None
        for x in sorted(set(a)):
            length = length + 1 if previous is not None and x == previous + 1 else 1
            previous = x
            expected = max(expected, length)
    elif n == 283:
        expected = sorted(a, key=lambda x: x == 0)
    elif n == 11:
        expected = max(
            min(a[i], a[j]) * (j - i) for i, j in combinations(range(len(a)), 2)
        )
    elif n == 15:
        got = normal(got)
        expected = sorted(
            {tuple(sorted(xs)) for xs in combinations(a, 3) if sum(xs) == 0}
        )
    elif n == 42:
        expected = sum(min(max(a[: i + 1]), max(a[i:])) - a[i] for i in range(len(a)))
    elif n == 3:
        expected = max((len(s) for s in pieces(a) if len(set(s)) == len(s)), default=0)
    elif n == 438:
        expected = [
            i
            for i in range(len(a) - len(b) + 1)
            if sorted(a[i : i + len(b)]) == sorted(b)
        ]
    elif n == 560:
        expected = sum(sum(xs) == b for xs in pieces(a))
    elif n == 239:
        expected = [max(a[i : i + b]) for i in range(len(a) - b + 1)]
    elif n == 76:
        valid_options = [s for s in pieces(a) if Counter(b) <= Counter(s)]
        t.assertEqual(len(got), min(map(len, valid_options), default=0))
        t.assertIn(got, valid_options or [""])
        return
    elif n == 53:
        expected = max(map(sum, pieces(a)))
    elif n == 56:
        expected = deepcopy(a)
        while True:
            for i, j in combinations(range(len(expected)), 2):
                x, y = expected[i], expected[j]
                if max(x[0], y[0]) <= min(x[1], y[1]):
                    expected[i] = [min(x[0], y[0]), max(x[1], y[1])]
                    del expected[j]
                    break
            else:
                break
        expected.sort()
        got.sort()
    elif n == 189:
        expected = [a[(i - b) % len(a)] for i in range(len(a))]
    elif n == 238:
        expected = [math.prod(a[:i] + a[i + 1 :]) for i in range(len(a))]
    elif n == 41:
        expected = next(i for i in range(1, len(a) + 2) if i not in a)
    elif n == 73:
        cols = list(zip(*a))
        expected = [
            [0 if 0 in row or 0 in cols[j] else x for j, x in enumerate(row)]
            for row in a
        ]
    elif n == 54:
        grid = a[:]
        expected = []
        while grid:
            expected.extend(grid.pop(0))
            grid = list(zip(*grid))[::-1]
    elif n == 48:
        expected = [list(row)[::-1] for row in zip(*a)]
    elif n in (74, 240):
        expected = any(b in row for row in a)
    elif n == 200:
        expected = components(a)
    elif n == 994:
        expected = oranges(a)
    elif n == 207:
        expected = reachability(a, b)
    elif n == 46:
        got = sorted(map(tuple, got))
        expected = sorted(permutations(a))
    elif n == 78:
        got = normal(got)
        expected = normal(
            subset for k in range(len(a) + 1) for subset in combinations(a, k)
        )
    elif n == 17:
        got = sorted(got)
        groups = ["", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"]
        expected = (
            sorted(map("".join, product(*(groups[int(c)] for c in a)))) if a else []
        )
    elif n == 39:
        got = normal(got)
        expected = normal(
            [x for x, m in zip(a, counts) for _ in range(m)]
            for counts in product(*(range(b // x + 1) for x in a))
            if sum(x * m for x, m in zip(a, counts)) == b
        )
    elif n == 22:
        got = sorted(got)
        expected = sorted(
            s for s in map("".join, product("()", repeat=2 * a)) if valid(s)
        )
    elif n == 79:

        def visit(i, j, k, used):
            if (
                not (0 <= i < len(a) and 0 <= j < len(a[0]))
                or (i, j) in used
                or a[i][j] != b[k]
            ):
                return False
            return k + 1 == len(b) or any(
                visit(x, y, k + 1, used | {(i, j)})
                for x, y in ((i, j - 1), (i, j + 1), (i - 1, j), (i + 1, j))
            )

        expected = any(
            visit(i, j, 0, set()) for i in range(len(a)) for j in range(len(a[0]))
        )
        t.assertEqual(inputs[0], a)
    elif n == 131:
        expected = []
        for mask in range(1 << (len(a) - 1)):
            cuts = (
                [0] + [i for i in range(1, len(a)) if (1 << (i - 1)) & mask] + [len(a)]
            )
            group = [a[i:j] for i, j in zip(cuts, cuts[1:])]
            if all(s == s[::-1] for s in group):
                expected.append(group)
        expected.sort()
        got.sort()
    elif n == 51:
        t.assertEqual(len(got), [0, 1, 0, 0, 2, 10, 4, 40, 92, 352][a])
        t.assertEqual(len(got), len(set(map(tuple, got))))
        for board in got:
            t.assertEqual(len(board), a)
            t.assertTrue(
                all(
                    len(row) == a and row.count("Q") == 1 and row.count(".") == a - 1
                    for row in board
                )
            )
            queens = [s.index("Q") for s in board]
            for direction in (-1, 0, 1):
                t.assertEqual(len({x + direction * i for i, x in enumerate(queens)}), a)
        return
    elif n == 35:
        expected = sum(x < b for x in a)
    elif n == 34:
        matches = [i for i, x in enumerate(a) if x == b]
        expected = [matches[0], matches[-1]] if matches else [-1, -1]
    elif n == 33:
        expected = a.index(b) if b in a else -1
    elif n == 153:
        expected = min(a)
    elif n == 4:
        expected = statistics.median(a + b)
    elif n == 20:
        expected = valid(a)
    elif n == 394:
        expected = a
        while "[" in expected:
            expected = re.sub(
                r"(\d+)\[([a-zA-Z]+)\]", lambda m: int(m[1]) * m[2], expected
            )
    elif n == 739:
        expected = [
            next((j - i for j in range(i + 1, len(a)) if a[j] > x), 0)
            for i, x in enumerate(a)
        ]
    elif n == 84:
        expected = max((min(s) * len(s) for s in pieces(a)), default=0)
    elif n == 215:
        expected = sorted(a)[-b]
    elif n == 347:
        frequency = Counter(a)
        t.assertEqual(len(set(got)), b)
        expected = sorted(frequency.values(), reverse=True)[:b]
        got = sorted([frequency[x] for x in got], reverse=True)
    elif n == 121:
        expected = max([0] + [y - x for x, y in combinations(a, 2)])
    elif n in (55, 45):
        dist = [0] + [float("inf")] * (len(a) - 1)
        for i in range(len(a)):
            for j in range(i + 1, min(i + 1 + a[i], len(a))):
                dist[j] = min(dist[j], dist[i] + 1)
        expected = math.isfinite(dist[-1]) if n == 55 else dist[-1]
    elif n == 763:
        cuts = [0] + [k for k in range(1, len(a) + 1) if not set(a[:k]) & set(a[k:])]
        expected = [y - x for x, y in zip(cuts, cuts[1:])]
    elif n == 70:
        expected = sum(math.comb(a - k, k) for k in range(a // 2 + 1))
    elif n == 118:
        expected = [[math.comb(i, j) for j in range(i + 1)] for i in range(a)]
    elif n == 198:
        expected = max(
            sum(x for i, x in enumerate(a) if mask & (1 << i))
            for mask in range(1 << len(a))
            if not mask & (mask << 1)
        )
    elif n in (279, 322):
        target, coins = (
            (a, [i * i for i in range(1, math.isqrt(a) + 1)]) if n == 279 else (b, a)
        )
        costs = {0: 0}
        q = deque([0])
        while q and target not in costs:
            x = q.popleft()
            for value in coins:
                y = x + value
                if y <= target and y not in costs:
                    costs[y] = costs[x] + 1
                    q.append(y)
        expected = costs.get(target, -1)
    elif n == 139:

        @functools.cache
        def can(s):
            return not s or any(s.startswith(w) and can(s[len(w) :]) for w in b)

        expected = can(a)
    elif n == 300:
        lengths = []
        for i, x in enumerate(a):
            lengths.append(
                1 + max((lengths[j] for j in range(i) if a[j] < x), default=0)
            )
        expected = max(lengths)
    elif n == 152:
        expected = max(math.prod(s) for s in pieces(a))
    elif n == 416:
        possible = {0}
        for x in a:
            possible |= {y + x for y in possible}
        expected = sum(a) % 2 == 0 and sum(a) // 2 in possible
    elif n == 32:
        expected = max((len(s) for s in pieces(a) if valid(s)), default=0)
    elif n == 62:

        @functools.cache
        def paths(i, j):
            return 1 if i == 1 or j == 1 else paths(i - 1, j) + paths(i, j - 1)

        expected = paths(a, b)
    elif n == 64:

        @functools.cache
        def mincost(i, j):
            if i < 0 or j < 0:
                return float("inf")
            return a[i][j] + (
                min(mincost(i - 1, j), mincost(i, j - 1)) if i or j else 0
            )

        expected = mincost(len(a) - 1, len(a[0]) - 1)
    elif n == 5:
        t.assertIn(got, a)
        t.assertEqual(got, got[::-1])
        expected = max(len(s) for s in pieces(a) if s == s[::-1])
        got = len(got)
    elif n in (1143, 72):

        @functools.cache
        def visit(i, j):
            if i == 0 or j == 0:
                return 0 if n == 1143 else i + j
            if a[i - 1] == b[j - 1]:
                return visit(i - 1, j - 1) + (n == 1143)
            if n == 1143:
                return max(visit(i - 1, j), visit(i, j - 1))
            return min(visit(i - 1, j), visit(i, j - 1), visit(i - 1, j - 1)) + 1

        expected = visit(len(a), len(b))
    elif n == 136:
        expected = next(v for v, c in Counter(a).items() if c == 1)
    elif n == 169:
        expected = Counter(a).most_common(1)[0][0]
    elif n == 75:
        expected = sorted(a)
    elif n == 31:
        options = sorted(set(permutations(a)))
        expected = list(options[(options.index(tuple(a)) + 1) % len(options)])
    elif n == 287:
        expected = next(k for k, count in Counter(a).items() if count > 1)
        t.assertEqual(inputs[0], a)
    else:
        raise AssertionError(f"missing oracle {n}")
    t.assertEqual(got, expected, (n, args))


def generated(n):
    rng = random.Random(80521 + n)

    def nums(size=None, lo=-4, hi=5):
        return [
            rng.randint(lo, hi)
            for _ in range(size if size is not None else rng.randrange(1, 11))
        ]

    def word(size=None, letters="abc"):
        return "".join(
            rng.choices(letters, k=size if size is not None else rng.randrange(1, 9))
        )

    if n == 51:
        for i in range(1, 10):
            yield [i]
        return
    if n in (22, 70):
        for i in range(1, 9 if n == 22 else 46):
            yield [i]
        return
    if n == 279:
        for i in list(range(1, 201)) + [9999, 10000]:
            yield [i]
        return
    for trial in range(45):
        a = nums()
        m = rng.randrange(1, 6)
        k = rng.randrange(1, len(a) + 1)
        r, c = rng.randint(1, 4), rng.randint(1, 5)
        if n == 1:
            x = rng.sample(range(-20, 21), rng.randrange(2, 10))
            yield [x, sum(rng.sample(x, 2))]
        elif n == 49:
            yield [[word(rng.randrange(0, 6)) for _ in a]]
        elif n in (128, 283, 53, 41, 300, 152):
            yield [a]
        elif n == 15:
            yield [a + [0, -1, 1]]
        elif n in (11, 42, 84, 198, 121):
            yield [nums(len(a) + 1, 0, 9)]
        elif n in (3, 5, 131, 763):
            yield [word()]
        elif n in (438, 76, 72, 1143):
            yield [word(), word(m)]
        elif n == 560:
            yield [a, rng.randint(-7, 7)]
        elif n in (239, 215):
            yield [a, k]
        elif n == 56:
            yield [[sorted(nums(2, 0, 12)) for _ in a]]
        elif n == 189:
            yield [a, rng.randint(0, 80)]
        elif n == 238:
            yield [a + [rng.randint(-1, 1)]]
        elif n in (73, 54, 48):
            yield [[nums(r if n == 48 else c) for _ in range(r)]]
        elif n in (74, 240):
            data = sorted(rng.sample(range(-50, 50), r * c))
            grid = [data[i : i + c] for i in range(0, len(data), c)]
            if n == 240 and trial % 2:
                grid = [[i * 2 + j * 3 for j in range(c)] for i in range(r)]
            yield [
                grid,
                rng.choice(sum(grid, [])) if trial % 2 else rng.randint(-50, 50),
            ]
        elif n == 160:
            common = nums(trial % 4, 1, 6)
            x, y = nums(r, 1, 9), nums(c, 1, 9)
            yield [common[0] if common else 0, x + common, y + common, r, c]
        elif n in (206, 234, 24, 148):
            yield [a + a[::-1] if trial % 3 == 0 else a]
        elif n in (141, 142):
            yield [a, rng.randrange(-1, len(a)) if trial % 2 else -1]
        elif n == 21:
            yield [sorted(a), sorted(nums())]
        elif n == 2:
            yield [[int(v) for v in str(rng.randrange(10**18))[::-1]] for _ in range(2)]
        elif n in (19, 25):
            yield [a, k]
        elif n == 138:
            yield [[[x, rng.choice([None, *range(len(a))])] for x in a]]
        elif n == 23:
            yield [[sorted(nums(rng.randrange(0, 6))) for _ in a]]
        elif n in TREES:
            vals = rng.sample(range(-60, 61), rng.randint(2, 18))
            if n == 108:
                yield [sorted(vals)]
            elif n == 105:
                root = tree(vals)
                yield [[p.val for p in nodes(root)], [p.val for p in nodes(root, "in")]]
            elif n == 230 or (n == 98 and trial % 2):
                root = tree(vals)
                for p, x in zip(nodes(root, "in"), sorted(vals)):
                    p.val = x
                order = [root]
                for p in order:
                    order.extend(child for child in (p.left, p.right) if child)
                yield [[p.val for p in order]] + (
                    [rng.randint(1, len(vals))] if n == 230 else []
                )
            elif n == 236:
                yield [vals, *rng.sample(vals, 2)]
            elif n == 437:
                yield [nums(15), rng.randint(-6, 6)]
            elif n == 101 and trial % 3 == 0:
                yield [[1, 2, 2, 3, 4, 4, 3]]
            else:
                yield [vals if trial % 2 else [v for x in vals for v in (x, None)]]
        elif n in SPECIAL:
            names = [SPECIAL[n]]
            arguments = [[r] if n == 146 else []]
            depth = 0
            for idx in range(40):
                if n == 146:
                    op = rng.choice(["put", "get"])
                    vals = nums(2 if op == "put" else 1, 0, 7)
                elif n == 208:
                    op = rng.choice(["insert", "search", "startsWith"])
                    vals = [word(rng.randrange(1, 5))]
                elif n == 155:
                    op = (
                        rng.choice(["push", "push", "getMin", "top", "pop"])
                        if depth
                        else "push"
                    )
                    vals = nums(1) if op == "push" else []
                    depth += int(op == "push") - int(op == "pop")
                else:
                    op = "addNum" if idx == 0 else rng.choice(["addNum", "findMedian"])
                    vals = nums(1) if op == "addNum" else []
                names.append(op)
                arguments.append(vals)
            yield [names, arguments]
        elif n == 200:
            yield [[list(word(c, "01")) for _ in range(r)]]
        elif n == 994:
            yield [[nums(c, 0, 2) for _ in range(r)]]
        elif n == 207:
            edges = list(permutations(range(m), 2))
            yield [
                m,
                [list(e) for e in rng.sample(edges, rng.randrange(len(edges) + 1))],
            ]
        elif n in (46, 78):
            yield [rng.sample(range(-8, 9), m)]
        elif n == 17:
            yield [word(rng.randrange(1, 5), "23456789")]
        elif n == 39:
            yield [rng.sample(range(2, 12), m), rng.randint(1, 14)]
        elif n == 79:
            yield [[list(word(c)) for _ in range(r)], word(m)]
        elif n in (35, 34):
            yield [sorted(a) if n == 34 else sorted(set(a)), rng.randint(-6, 7)]
        elif n in (33, 153):
            x = sorted(set(a))
            i = rng.randrange(len(x))
            yield [x[i:] + x[:i]] + ([rng.randint(-4, 6)] if n == 33 else [])
        elif n == 4:
            yield [sorted(a), sorted(nums(trial % 6))]
        elif n in (20, 32):
            yield [word(2 * m, "()[]{}" if n == 20 else "()")]
        elif n == 394:
            yield [f"{m}[{word(2)}{r}[{word(1)}]]10[b]"]
        elif n == 739:
            yield [nums(15, 30, 90)]
        elif n == 347:
            yield [a, rng.randint(1, len(set(a)))]
        elif n in (55, 45):
            yield [nums(12, int(n == 45), 4)]
        elif n == 118:
            yield [rng.randint(1, 30)]
        elif n == 322:
            yield [nums(4, 1, 10), rng.randint(0, 50)]
        elif n == 139:
            yield [word(9), sorted({word(rng.randrange(1, 4)) for _ in range(7)})]
        elif n == 416:
            yield [nums(11, 1, 20)]
        elif n == 62:
            yield [r, c]
        elif n == 64:
            yield [[nums(c, 0, 15) for _ in range(r)]]
        elif n == 136:
            x = rng.sample(range(-20, 20), m)
            values = x + x[:-1]
            rng.shuffle(values)
            yield [values]
        elif n == 169:
            values = a + [r] * (len(a) + 1)
            rng.shuffle(values)
            yield [values]
        elif n == 75:
            yield [nums(18, 0, 2)]
        elif n == 31:
            yield [nums(m + 1, 1, 4)]
        elif n == 287:
            values = list(range(1, m + 1)) + [rng.randint(1, m)]
            rng.shuffle(values)
            yield [values]
        else:
            raise ValueError(f"No generated inputs for {n}")


def exercise(t, n, alternative=None):
    q = ROWS[n] if alternative is None else alternative
    src = (
        solution_path(n)
        if alternative is None
        else solution_path(n).with_name("alternative.py")
        if PACKAGE
        else BASE / "staged" / q.get("folder", "alternatives") / q["python_solution"]
    )
    if PACKAGE:
        meta = q["tests"]
        t.assertEqual(
            hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest(),
            q["tests_sha256"],
        )
    else:
        source = BASE / "source/questions" / (q["slug"] + ".json")
        meta = json.loads(source.read_text())["question"]
        t.assertEqual(
            hashlib.sha256(source.read_bytes()).hexdigest(), q["snapshot_sha256"]
        )
    t.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), q["source_sha256"])
    info = json.loads(meta["metaData"])
    env = {"ListNode": ListNode, "TreeNode": TreeNode, "Node": ListNode}
    cls = runpy.run_path(str(src), init_globals=env)[SPECIAL.get(n, "Solution")]
    method = cls if n in SPECIAL else getattr(cls(), info["name"])
    args_count = 2 if n in SPECIAL else len(info["params"])
    lines = [json.loads(line) for line in meta["exampleTestcases"].splitlines()]
    t.assertTrue(lines)
    t.assertEqual(len(lines) % args_count, 0)
    public = [lines[i : i + args_count] for i in range(0, len(lines), args_count)]
    extra = list(generated(n))
    for args in public + extra:
        if n in SPECIAL:
            check_design(t, n, cls, args)
        elif n in LINKED:
            check_list(t, n, method, args)
        elif n in TREES:
            check_tree(t, n, method, args)
        else:
            check_values(t, n, method, args)
    STATS[n] = {
        "slug": q["slug"],
        "public_inputs": len(public),
        "generated": len(extra),
        "source_sha256": q["source_sha256"],
        "snapshot_sha256": q["snapshot_sha256"],
        "status": "local_passed",
    }


class HotTests(unittest.TestCase):
    pass


for number in ROWS:
    setattr(HotTests, f"test_{number:04d}", lambda self, n=number: exercise(self, n))


if __name__ == "__main__":
    runner = unittest.main(verbosity=2, exit=False)
    print(
        "tested",
        len(STATS),
        "public",
        sum(r["public_inputs"] for r in STATS.values()),
        "generated",
        sum(r["generated"] for r in STATS.values()),
    )
    ok = runner.result.wasSuccessful() and len(STATS) == 100
    if ok and not PACKAGE:
        (BASE / "reports/hot100_local.json").write_text(
            json.dumps(STATS, ensure_ascii=False, indent=2) + "\n"
        )
    raise SystemExit(not ok)
