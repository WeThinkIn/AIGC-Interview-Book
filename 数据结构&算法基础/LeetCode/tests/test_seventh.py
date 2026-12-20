"""Check CN examples and independent oracles for 601 to 700."""

import sys, unittest, random, math, re
from collections import Counter, deque, defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product, groupby
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode
from test_lcr_a import random_bst
from test_core import serialize

BATCH = Batch("seventh", dict(TreeNode=TreeNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


def queue_model(t, cls, n, ops, vals):
    k = vals[0][0]
    q = cls(k)
    model = deque()
    results = [None]
    for op, row in zip(ops[1:], vals[1:], strict=True):
        if op in ("enQueue", "insertLast", "insertFront"):
            result = len(model) < k
            if result:
                if op == "insertFront":
                    model.appendleft(*row)
                else:
                    model.append(*row)
        elif op in ("deleteLast", "deleteFront", "deQueue"):
            result = bool(model)
            if result:
                if op == "deleteLast":
                    model.pop()
                else:
                    model.popleft()
        elif op == "isEmpty":
            result = not model
        elif op == "isFull":
            result = len(model) == k
        elif op in ("getFront", "Front"):
            result = model[0] if model else -1
        else:
            result = model[-1] if model else -1
        got = getattr(q, op)(*row)
        t.assertIs(type(got), type(result))
        t.assertEqual(got, result)
        results.append(got)
    return results


def tree_check(t, n, fn, args):
    root = tree(args[0])
    if n == 606:

        def render(p):
            if not p:
                return ""
            return (
                str(p.val)
                + ("(" + render(p.left) + ")" if p.left or p.right else "")
                + ("(" + render(p.right) + ")" if p.right else "")
            )

        return fn(root), render(root)
    if n == 617:

        def merged(x, y):
            if not (x and y):
                return x or y
            return TreeNode(
                x.val + y.val, merged(x.left, y.left), merged(x.right, y.right)
            )

        other = tree(args[1])
        expected = serialize(merged(root, other))
        return serialize(fn(root, other)), expected
    if n == 623:
        val, depth = args[1:]

        def insert(p, d, left):
            if d == 1:
                return TreeNode(val, p if left else None, None if left else p)
            if p:
                p.left = insert(p.left, d - 1, True)
                p.right = insert(p.right, d - 1, False)
            return p

        expect = serialize(insert(tree(args[0]), depth, True))
        return serialize(fn(root, val, depth)), expect
    if n in (637, 655, 662):
        levels = defaultdict(list)

        def visit(p, depth, index):
            if p:
                levels[depth].append((index, p.val))
                visit(p.left, depth + 1, 2 * index)
                visit(p.right, depth + 1, 2 * index + 1)

        visit(root, 0, 1)
        if n == 637:
            want = [sum(x for i, x in row) / len(row) for row in levels.values()]
        if n == 662:
            want = max(row[-1][0] - row[0][0] + 1 for row in levels.values())
        if n == 655:
            width = (1 << len(levels)) - 1
            want = [[""] * width for _ in levels]

            def paint(p, d, lo, hi):
                if p:
                    mid = (lo + hi) // 2
                    want[d][mid] = str(p.val)
                    paint(p.left, d + 1, lo, mid)
                    paint(p.right, d + 1, mid + 1, hi)

            paint(root, 0, 0, width)
        return fn(root), want
    if n == 669:

        def rebuild(p):
            if not p:
                return None
            l, r = rebuild(p.left), rebuild(p.right)
            return TreeNode(p.val, l, r) if args[1] <= p.val <= args[2] else l or r

        want = serialize(rebuild(root))
        return serialize(fn(root, *args[1:])), want
    if n == 671:
        values = sorted({x.val for x in nodes(root)})
        return fn(root), values[1] if len(values) > 1 else -1
    if n == 687:
        edges = defaultdict(list)
        for p in nodes(root):
            for q in (p.left, p.right):
                if q and q.val == p.val:
                    edges[p].append(q)
                    edges[q].append(p)

        def dist(p, last=None):
            return max([0] + [1 + dist(q, p) for q in edges[p] if q != last])

        return fn(root), max(map(dist, nodes(root)), default=0)
    if n == 700:
        target = next((p for p in nodes(root) if p.val == args[1]), None)
        got = fn(root, args[1])
        t.assertIs(got, target)
        return serialize(got), serialize(target)
    raise AssertionError(n)


def activities(tasks, delay):
    @lru_cache(None)
    def visit(count, ready):
        if sum(count) == 0:
            return 0
        can = [i for i in range(len(count)) if count[i] and ready[i] == 0]
        after = [max(0, x - 1) for x in ready]
        if not can:
            return 1 + visit(count, tuple(after))
        return 1 + min(
            visit(
                count[:i] + (count[i] - 1,) + count[i + 1 :],
                tuple(after[:i] + [delay] + after[i + 1 :]),
            )
            for i in can
        )

    count = tuple(Counter(tasks).values())
    return visit(count, (0,) * len(count))


def solve_senate(s):
    data = list(s)
    while len(set(data)) > 1:
        first = data.pop(0)
        data.remove("D" if first == "R" else "R")
        data.append(first)
    return "Radiant" if data[0] == "R" else "Dire"


def decodings(s):
    @lru_cache(None)
    def ways(w):
        if not w:
            return 1
        if w.startswith("0"):
            return 0
        return ways(w[1:]) + (ways(w[2:]) if len(w) >= 2 and int(w[:2]) <= 26 else 0)

    return (
        sum(
            ways("".join(parts))
            for parts in product(*["123456789" if c == "*" else c for c in s])
        )
        % 1000000007
    )


def printer(s):
    @lru_cache(None)
    def best(i, j):
        if i == j:
            return 1
        if s[i] == s[j]:
            return best(i, j - 1)
        return min(best(i, k) + best(k + 1, j) for k in range(i, j))

    return best(0, len(s) - 1)


@lru_cache(None)
def card_values(p):
    if len(p) == 1:
        return {Fraction(p[0])}
    values = set()
    for i in range(1, len(p)):
        for x in card_values(p[:i]):
            for y in card_values(p[i:]):
                values.update((x + y, x - y, x * y))
                if y:
                    values.add(x / y)
    return values


def shortest(forest):
    vertices = [(i, j) for i, row in enumerate(forest) for j, x in enumerate(row) if x]
    d = {
        (p, q): 0
        if p == q
        else 1
        if abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1
        else 10**6
        for p in vertices
        for q in vertices
    }
    for k in vertices:
        for p in vertices:
            for q in vertices:
                d[p, q] = min(d[p, q], d[p, k] + d[k, q])
    route = [(0, 0)] + sorted(
        [p for p in vertices if forest[p[0]][p[1]] > 1],
        key=lambda p: forest[p[0]][p[1]],
    )
    cost = sum(d.get((p, q), 10**6) for p, q in zip(route, route[1:]))
    return cost if cost < 10**6 else -1


def valid_tree(edges):
    children = defaultdict(list)
    roots = set(range(1, len(edges) + 2))
    for x, y in edges:
        children[x].append(y)
        roots.discard(y)
    if len(roots) != 1:
        return False
    seen = set()
    stack = list(roots)
    while stack:
        x = stack.pop()
        if x in seen:
            return False
        seen.add(x)
        stack.extend(children[x])
    return len(seen) == len(edges) + 1


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (622, 641):
        got = want = queue_model(t, fn, n, *args)
    elif n in (606, 617, 623, 637, 655, 662, 669, 671, 687, 700):
        got, want = tree_check(t, n, fn, args)
    elif n == 654:

        def build(v):
            if v:
                k = v.index(max(v))
                return TreeNode(v[k], build(v[:k]), build(v[k + 1 :]))

        got = serialize(fn(a))
        want = serialize(build(a))
    else:
        got = fn(*deepcopy(args))
        if n == 605:

            def fits(s):
                v = a[:]
                for i in s:
                    v[i] = 1
                return all(not (x and y) for x, y in zip(v, v[1:]))

            want = any(
                fits(s)
                for s in combinations([i for i, x in enumerate(a) if not x], args[1])
            )
        elif n == 611:
            want = sum(sum(xs) > 2 * max(xs) for xs in combinations(a, 3))
        elif n == 621:
            want = activities(*args)
        elif n == 624:
            want = max(abs(x - y) for u, v in combinations(a, 2) for x in u for y in v)
        elif n == 628:
            want = max(math.prod(s) for s in combinations(a, 3))
        elif n == 629:
            want = sum(
                sum(x > y for x, y in combinations(perm, 2)) == args[1]
                for perm in permutations(range(a))
            )
        elif n == 630:

            def valid(s):
                total = 0
                for duration, d in sorted(s, key=lambda x: x[1]):
                    total += duration
                    if total > d:
                        return False
                return True

            want = max(len(s) for s in subsets(a) if valid(s))
        elif n == 632:
            want = list(
                min(
                    ((min(row), max(row)) for row in product(*a)),
                    key=lambda x: (x[1] - x[0], x[0]),
                )
            )
        elif n == 633:
            want = any(
                math.isqrt(a - x * x) ** 2 + x * x == a
                for x in range(math.isqrt(a) + 1)
            )
        elif n == 636:
            want = [0] * a
            trace = {}
            stack = []
            for line in args[1]:
                idx, op, stamp = line.split(":")
                if op == "start":
                    stack.append((int(idx), int(stamp)))
                else:
                    i, l = stack.pop()
                    for j in range(l, int(stamp) + 1):
                        trace.setdefault(j, i)
            for x in trace.values():
                want[x] += 1
        elif n == 638:
            price, bag, needs = args

            @lru_cache(None)
            def cost(i, vec):
                if i == len(bag):
                    return sum(x * y for x, y in zip(price, vec))
                offer = bag[i]
                cap = min(x // y for x, y in zip(vec, offer) if y)
                return min(
                    k * offer[-1]
                    + cost(i + 1, tuple(x - k * y for x, y in zip(vec, offer)))
                    for k in range(cap + 1)
                )

            want = cost(0, tuple(needs))
        elif n == 639:
            want = decodings(a)
        elif n == 640:

            def value(s, x):
                return sum(
                    (int(k) if k not in ("", "+", "-") else -1 if k == "-" else 1)
                    * (x if c else 1)
                    for k, c in re.findall(r"([+-]?(?:[0-9]+)?)(x?)", s)
                    if k or c
                )

            left, right = a.split("=")
            roots = [x for x in range(-100, 101) if value(left, x) == value(right, x)]
            want = (
                "Infinite solutions"
                if len(roots) > 1
                else "No solution"
                if not roots
                else f"x={roots[0]}"
            )
        elif n == 643:
            want = max(
                sum(a[i : i + args[1]]) / args[1] for i in range(len(a) - args[1] + 1)
            )
        elif n == 645:
            want = [
                next(x for x in a if a.count(x) > 1),
                next(x for x in range(1, len(a) + 1) if x not in a),
            ]
        elif n == 646:
            ordered = sorted(a)
            want = max(
                len(s)
                for s in subsets(ordered)
                if all(x[1] < y[0] for x, y in zip(s, s[1:]))
            )
        elif n == 649:
            want = solve_senate(a)
        elif n == 650:
            q = deque([(1, 0, 0)])
            seen = set()
            while q:
                x, b, want = q.popleft()
                if x == a:
                    break
                if (x, b) in seen:
                    continue
                seen.add((x, b))
                q.append((x, x, want + 1))
                if x + b <= a:
                    q.append((x + b, b, want + 1))
        elif n == 657:
            want = sum({"U": 1j, "D": -1j, "L": -1, "R": 1}[x] for x in a) == 0
        elif n == 658:
            want = sorted(sorted(a, key=lambda x: (abs(x - args[2]), x))[: args[1]])
        elif n == 659:

            @lru_cache(None)
            def partition(v):
                if not v:
                    return True
                rest = list(v)
                for i in range(len(v)):
                    if v[0] + i not in rest:
                        break
                    rest.remove(v[0] + i)
                    if i >= 2 and partition(tuple(rest)):
                        return True
                return False

            want = partition(tuple(a))
        elif n == 661:

            def avg(i, j):
                cells = [
                    v
                    for r, row in enumerate(a)
                    for c, v in enumerate(row)
                    if abs(i - r) <= 1 and abs(j - c) <= 1
                ]
                return sum(cells) // len(cells)

            want = [[avg(i, j) for j in range(len(row))] for i, row in enumerate(a)]
        elif n == 664:
            want = printer(a)

        elif n == 665:
            want = any(
                sorted(b) == b
                for i in range(len(a))
                for v in a
                for b in [a[:i] + [v] + a[i + 1 :]]
            )
        elif n == 667:
            t.assertEqual(sorted(got), list(range(1, a + 1)))
            t.assertEqual(len({abs(x - y) for x, y in zip(got, got[1:])}), args[1])
            return
        elif n == 668:
            want = sorted(
                i * j for i in range(1, a + 1) for j in range(1, args[1] + 1)
            )[args[2] - 1]
        elif n == 670:
            digits = list(str(a))
            want = a
            for i, j in combinations(range(len(digits)), 2):
                digits[i], digits[j] = digits[j], digits[i]
                want = max(want, int("".join(digits)))
                digits[i], digits[j] = digits[j], digits[i]
        elif n == 672:
            states = {(1,) * a}
            for _ in range(args[1]):
                states = {
                    tuple(v ^ int(f(i)) for i, v in enumerate(lamps, 1))
                    for lamps in states
                    for f in (
                        lambda i: True,
                        lambda i: i % 2 == 0,
                        lambda i: i % 2 == 1,
                        lambda i: i % 3 == 1,
                    )
                }
            want = len(states)
        elif n == 673:
            lengths = Counter(
                len(v) for v in subsets(a) if all(x < y for x, y in zip(v, v[1:]))
            )
            want = lengths[max(lengths)]
        elif n == 674:
            want = max(
                j - i
                for i in range(len(a))
                for j in range(i + 1, len(a) + 1)
                if all(x < y for x, y in zip(a[i:j], a[i + 1 : j]))
            )
        elif n == 675:
            want = shortest(a)
        elif n == 678:
            states = {0}
            for x in a:
                states = {
                    v + add
                    for v in states
                    for add in {"(": [1], ")": [-1], "*": [-1, 0, 1]}[x]
                    if v + add >= 0
                }
            want = 0 in states
        elif n == 679:
            want = any(24 in card_values(p) for p in permutations(a))
        elif n == 682:
            past = [[]]
            for op in a:
                scores = past[-1]
                if op == "C":
                    past.pop()
                elif op == "D":
                    past.append(scores + [scores[-1] * 2])
                elif op == "+":
                    past.append(scores + [sum(scores[-2:])])
                else:
                    past.append(scores + [int(op)])
            want = sum(past[-1])
        elif n == 685:
            want = next(
                a[i]
                for i in range(len(a) - 1, -1, -1)
                if valid_tree(a[:i] + a[i + 1 :])
            )
        elif n == 686:
            want = next((i for i in range(1, len(args[1]) + 3) if args[1] in a * i), -1)
        elif n == 688:
            _, k, x, y = args
            p = {(x, y): 1.0}
            for _ in range(k):
                step = defaultdict(float)
                for (i, j), prob in p.items():
                    for u, v in product(range(a), repeat=2):
                        if (i - u) ** 2 + (j - v) ** 2 == 5:
                            step[u, v] += prob / 8
                p = step
            want = sum(p.values())
        elif n == 689:
            k = args[1]
            choices = [
                s
                for s in combinations(range(len(a) + 1 - k), 3)
                if s[1] - s[0] >= k and s[2] - s[1] >= k
            ]
            want = list(max(choices, key=lambda s: sum(sum(a[i : i + k]) for i in s)))
        elif n == 691:
            q = deque([(args[1], 0)])
            seen = set()
            want = -1
            while q:
                remain, d = q.popleft()
                if not remain:
                    want = d
                    break
                if remain in seen:
                    continue
                seen.add(remain)
                for w in a:
                    b = remain
                    for c in w:
                        b = b.replace(c, "", 1)
                    if b != remain:
                        q.append((b, d + 1))
        elif n == 692:
            want = sorted(set(a), key=lambda x: (-a.count(x), x))[: args[1]]
        elif n == 693:
            want = all(b not in bin(a)[2:] for b in ("00", "11"))
        elif n == 696:
            want = sum(
                len(list(groupby(a[i:j]))) == 2 and a[i:j].count("0") * 2 == j - i
                for i in range(len(a))
                for j in range(i + 1, len(a) + 1)
            )
        elif n == 697:
            degree = max(Counter(a).values())
            want = min(
                j - i
                for i in range(len(a))
                for j in range(i + 1, len(a) + 1)
                if max(Counter(a[i:j]).values()) == degree
            )
        elif n == 698:
            k = args[1]

            def fill(i, sums):
                if i == len(a):
                    return len(set(sums)) == 1
                for j in range(k):
                    if sums[j] in sums[:j]:
                        continue
                    if sums[j] + a[i] <= sum(a) // k and fill(
                        i + 1, sums[:j] + [sums[j] + a[i]] + sums[j + 1 :]
                    ):
                        return True
                return False

            want = fill(0, [0] * k)
        elif n == 699:
            heights = Counter()
            want = []
            for start, side in a:
                h = max(heights[i] for i in range(start, start + side)) + side
                for i in range(start, start + side):
                    heights[i] = h
                want.append(max(heights.values()))
        else:
            raise AssertionError(n)
    if n in (643, 688):
        t.assertAlmostEqual(got, want, places=7)
        if expected is not None:
            t.assertAlmostEqual(got, expected, places=5)
    else:
        t.assertEqual(got, want, args)
        if expected is not None:
            t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def seq(k, a=-4, b=4):
        return [ri(a, b) for _ in range(k)]

    def word(k, letters="abc"):
        return "".join(r.choices(letters, k=k))

    def randtree(k):
        return [ri(-5, 5) if x is not None else x for x in random_bst(r, k)]

    for i in range(52 if n not in (629, 679, 675) else 20):
        k = ri(1, 8)
        if n == 605:
            a = [0] * k
            for j in range(k):
                if (not j or not a[j - 1]) and r.randrange(2):
                    a[j] = 1
            yield [a, ri(0, k)]
        elif n in (606, 637, 655, 662, 687):
            yield [randtree(k)]
        elif n == 611:
            yield [seq(k, 0, 9)]
        elif n == 617:
            yield [randtree(k), randtree(ri(0, 10))]
        elif n == 621:
            yield [list(word(k, "ABC")), ri(0, 4)]
        elif n in (622, 641):
            ops = ["MyCircularQueue" if n == 622 else "MyCircularDeque"]
            vals = [[k]]
            names = ["isEmpty", "isFull"] + (
                ["enQueue", "enQueue", "deQueue", "Front", "Rear"]
                if n == 622
                else [
                    "insertFront",
                    "insertLast",
                    "deleteFront",
                    "deleteLast",
                    "getFront",
                    "getRear",
                ]
            )
            for _ in range(80):
                op = r.choice(names)
                ops.append(op)
                vals.append(
                    [ri(0, 100)] if op.startswith("insert") or op == "enQueue" else []
                )
            yield [ops, vals]
        elif n == 623:
            a = randtree(k)

            def height(p):
                return 1 + max(height(p.left), height(p.right)) if p else 0

            yield [a, ri(-5, 5), ri(1, height(tree(a)) + 1)]
        elif n == 624:
            yield [[sorted(seq(ri(1, 5))) for i in range(k + 1)]]
        elif n == 628:
            yield [seq(k + 2)]
        elif n == 629:
            yield [min(k, 7), ri(0, k * k // 2)]
        elif n == 630:
            yield [[[ri(1, 9), ri(1, 20)] for _ in range(k)]]
        elif n == 632:
            yield [[sorted(seq(ri(1, 4))) for _ in range(min(k, 5))]]
        elif n == 633:
            yield [ri(0, 4000)]
        elif n == 636:
            logs = []

            def event(time, depth):
                name = r.randrange(k)
                logs.append(f"{name}:start:{time}")
                time += ri(1, 3)
                if depth < 3:
                    for j in range(ri(0, 2)):
                        time = event(time, depth + 1)
                logs.append(f"{name}:end:{time}")
                return time + 1

            event(0, 0)
            yield [k, logs]
        elif n == 638:
            d = min(k, 4)
            bag = []
            for _ in range(k):
                quantities = seq(d, 0, 3)
                if not any(quantities):
                    quantities[0] = 1
                bag.append(quantities + [ri(0, 12)])
            yield [seq(d, 0, 8), bag, seq(d, 0, 4)]
        elif n == 639:
            yield [word(k, "01236*")[:3] + word(k, "012789")]
        elif n == 640:
            x = ri(-10, 10)
            p, q, b = seq(3, -5, 5)
            c = p * x + b - q * x
            if p == q and r.randrange(2):
                c += 1
            yield [f"{p}x{b:+}={q}x{c:+}"]
        elif n == 643:
            yield [seq(k), ri(1, k)]
        elif n == 645:
            a = list(range(1, k + 2))
            x, y = r.sample(range(k + 1), 2)
            a[x] = a[y]
            r.shuffle(a)
            yield [a]
        elif n == 646:
            yield [[sorted(r.sample(range(-6, 7), 2)) for _ in range(k)]]
        elif n == 649:
            yield [word(k + 2, "RD")]
        elif n == 650:
            yield [ri(1, 70)]
        elif n == 654:
            yield [r.sample(range(50), k)]
        elif n == 657:
            yield [word(k, "UDLR")]
        elif n == 658:
            yield [sorted(seq(k)), ri(1, k), ri(-7, 7)]
        elif n == 659:
            yield [sorted(seq(k + 3, 0, 5))]
        elif n == 661:
            yield [[seq(k, 0, 255) for _ in range(ri(1, 6))]]
        elif n == 664:
            yield [word(k + 2)]
        elif n in (665, 673, 674, 697):
            yield [seq(k)]
        elif n == 667:
            yield [k + 1, ri(1, k)]
        elif n == 668:
            h = ri(1, 10)
            yield [k, h, ri(1, k * h)]
        elif n == 669:
            yield [random_bst(r, k), *sorted(seq(2, 0, 200))]
        elif n == 670:
            yield [ri(0, 10**8)]
        elif n == 671:

            def small(h):
                if h == 0 or r.randrange(4) == 0:
                    return TreeNode(ri(1, 6))
                l, rp = small(h - 1), small(h - 1)
                return TreeNode(min(l.val, rp.val), l, rp)

            yield [serialize(small(3))]
        elif n == 672:
            yield [k, ri(0, 7)]
        elif n == 675:
            h, w = ri(1, 4), ri(1, 4)
            v = [0 if r.randrange(4) == 0 else i + 2 for i in range(w * h)]
            if not any(v):
                v[0] = 2
            r.shuffle(v)
            yield [[v[i : i + w] for i in range(0, len(v), w)]]
        elif n == 678:
            yield [word(k * 2, "(*)")]
        elif n == 679:
            yield [seq(4, 1, 9)]
        elif n == 682:
            ops = []
            count = 0
            for _ in range(15):
                op = r.choice(
                    [str(ri(-5, 5))]
                    + (["C", "D"] if count else [])
                    + (["+"] if count >= 2 else [])
                )
                count += -1 if op == "C" else 1
                ops.append(op)
            yield [ops]
        elif n == 685:
            order = r.sample(range(1, k + 3), k + 2)
            edges = [[r.choice(order[:j]), order[j]] for j in range(1, len(order))]
            edges.append(
                r.choice(
                    [[x, y] for x, y in permutations(order, 2) if [x, y] not in edges]
                )
            )
            r.shuffle(edges)
            yield [edges]
        elif n == 686:
            a = word(k)
            yield [a, word(k + 1) if r.randrange(2) else (a * 3)[1 : k * 2]]
        elif n == 688:
            yield [k, ri(0, 6), r.randrange(k), r.randrange(k)]
        elif n == 689:
            width = ri(1, 3)
            yield [seq(k + 3 * width, 1, 5), width]
        elif n == 691:
            yield [[word(ri(1, 4)) for _ in range(k)], word(k)]
        elif n == 692:
            words = [word(ri(1, 3)) for _ in range(k)]
            yield [words, ri(1, len(set(words)))]
        elif n == 693:
            yield [ri(1, 5000)]
        elif n == 696:
            yield [word(k * 2, "01")]
        elif n == 698:
            yield [seq(k, 1, 6), ri(1, k)]
        elif n == 699:
            yield [[[ri(1, 17), ri(1, 7)] for _ in range(k)]]
        elif n == 700:
            a = random_bst(r, k)
            yield [a, r.choice([x for x in a if x is not None] + [201])]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        605,
        606,
        611,
        617,
        621,
        622,
        623,
        624,
        628,
        629,
        630,
        632,
        633,
        636,
        637,
        638,
        639,
        640,
        641,
        643,
        645,
        646,
        649,
        650,
        654,
        655,
        657,
        658,
        659,
        661,
        662,
        664,
        665,
        667,
        668,
        669,
        670,
        671,
        672,
        673,
        674,
        675,
        678,
        679,
        682,
        685,
        686,
        687,
        688,
        689,
        691,
        692,
        693,
        696,
        697,
        698,
        699,
        700,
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
