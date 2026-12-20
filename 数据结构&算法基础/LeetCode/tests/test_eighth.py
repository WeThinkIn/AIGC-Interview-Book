"""Check CN examples and independent oracles for 701 to 800."""

import sys, unittest, random, math, re, string
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product
from pathlib import Path
from functools import lru_cache
from fractions import Fraction

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode
from test_lcr_a import random_bst

BATCH = Batch("eighth", dict(TreeNode=TreeNode))
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


def objects(t, n, cls, ops, vals):
    obj = cls(*vals[0])
    model = {}
    cover = set()
    booking = Counter()
    result = [None]
    for op, args in zip(ops[1:], vals[1:], strict=True):
        got = getattr(obj, op)(*args)
        want = None
        if n == 706:
            if op == "put":
                model[args[0]] = args[1]
            elif op == "get":
                want = model.get(args[0], -1)
            else:
                model.pop(args[0], None)
        elif n == 715:
            if op == "addRange":
                cover.update(range(*args))
            elif op == "removeRange":
                cover.difference_update(range(*args))
            else:
                want = all(i in cover for i in range(*args))
        elif n in (731, 732):
            if n == 731:
                want = all(booking[i] < 2 for i in range(*args))
            if n == 732 or want:
                booking.update(range(*args))
            if n == 732:
                want = max(booking.values())
        elif n == 745:
            want = max(
                (
                    i
                    for i, w in enumerate(vals[0][0])
                    if w.startswith(args[0]) and w.endswith(args[1])
                ),
                default=-1,
            )
        t.assertIs(type(got), type(want))
        t.assertEqual(got, want, (op, args))
        result.append(got)
    return result


def no_comments(lines):
    block = False
    text = ""
    out = []
    for line in lines:
        pos = 0
        while pos < len(line):
            if block:
                if line[pos : pos + 2] == "*/":
                    block = False
                    pos += 2
                else:
                    pos += 1
            elif line[pos : pos + 2] == "//":
                break
            elif line[pos : pos + 2] == "/*":
                block = True
                pos += 2
            else:
                text += line[pos]
                pos += 1
        if not block and text:
            out.append(text)
            text = ""
    return out


def atoms(s):
    stack = [Counter()]
    for sym, n in re.findall(r"([A-Z][a-z]*|\(|\))([0-9]*)", s):
        size = int(n or "1")
        if sym == "(":
            stack.append(Counter())
        elif sym == ")":
            data = stack.pop()
            for k, v in data.items():
                stack[-1][k] += v * size
        else:
            stack[-1][sym] += size
    return "".join(x + (str(v) if v > 1 else "") for x, v in sorted(stack[0].items()))


def cherries(a):
    n = len(a)
    paths = []

    def walk(i, j, taken):
        if i >= n or j >= n or a[i][j] < 0:
            return
        if a[i][j] > 0:
            taken = taken | {(i, j)}
        if i == j == n - 1:
            paths.append(taken)
            return
        walk(i + 1, j, taken)
        walk(i, j + 1, taken)

    walk(0, 0, set())
    return max((len(x | y) for x in paths for y in paths), default=0)


def region_count(a):
    m, n = len(a), len(a[0])
    empty = {(i, j) for i, row in enumerate(a) for j, v in enumerate(row) if v == 0}
    active = {(i, j) for i, row in enumerate(a) for j, v in enumerate(row) if v == 1}
    edges = lambda p: {(p[0] + x, p[1] + y) for x, y in DIRS}
    cost = 0
    while active:
        groups = []
        pending = active.copy()
        while pending:
            p = min(pending)
            g = {p}
            pending.remove(p)
            while True:
                expand = set().union(*(edges(p) for p in g)) & pending
                if not expand:
                    break
                g.update(expand)
                pending -= expand
            contacts = [u for p in g for u in edges(p) if u in empty]
            groups.append((g, set(contacts), len(contacts)))
        big = max(groups, key=lambda x: len(x[1]))
        if not big[1]:
            break
        active -= big[0]
        cost += big[2]
        groups.remove(big)
        for _, outside, _ in groups:
            active.update(outside)
            empty -= outside
    return cost


def special(s):
    balance = 0
    for c in s:
        balance += 1 if c == "1" else -1
        if balance < 0:
            return False
    return balance == 0


def swaps(s):
    seen = {s}
    q = [s]
    for curr in q:
        for i, j, k in combinations(range(len(curr) + 1), 3):
            if special(curr[i:j]) and special(curr[j:k]):
                nxt = curr[:i] + curr[j:k] + curr[i:j] + curr[k:]
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
    return max(seen)


@lru_cache(None)
def puzzle():
    dist = {(1, 2, 3, 4, 5, 0): 0}
    todo = list(dist)
    for p in todo:
        i = p.index(0)
        for j in range(6):
            if abs(i // 3 - j // 3) + abs(i % 3 - j % 3) == 1:
                v = list(p)
                v[i], v[j] = v[j], v[i]
                key = tuple(v)
                if key not in dist:
                    dist[key] = dist[p] + 1
                    todo.append(key)
    return dist


def chessboard(a):
    def distance(p):
        count = 0
        p = list(p)
        for i in range(len(p)):
            if p[i] != i:
                j = p.index(i)
                p[i], p[j] = p[j], p[i]
                count += 1
        return count

    order = list(permutations(range(len(a))))
    return min(
        (
            distance(row) + distance(col)
            for row in order
            for col in order
            if all(
                a[x][y] == ((i + j + a[row[0]][col[0]]) & 1)
                for i, x in enumerate(row)
                for j, y in enumerate(col)
            )
        ),
        default=-1,
    )


@lru_cache(None)
def games():
    seen = {" " * 9}
    q = list(seen)
    lines = (
        [(0, 4, 8), (2, 4, 6)]
        + [(i, i + 3, i + 6) for i in range(3)]
        + [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(3)]
    )
    for s in q:
        if any(s[i] != " " and s[i] == s[j] == s[k] for i, j, k in lines):
            continue
        who = "X" if s.count("X") == s.count("O") else "O"
        for i, c in enumerate(s):
            if c == " ":
                nxt = s[:i] + who + s[i + 1 :]
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
    return seen


@lru_cache(None)
def tilings(n):
    cells = frozenset(product(range(2), range(n)))
    pieces = []
    for x, y in cells:
        for dx, dy in [(1, 0), (0, 1)]:
            p = {(x, y), (x + dx, y + dy)}
            if p <= cells:
                pieces.append(p)
    for y in range(n - 1):
        for piece in combinations(product(range(2), (y, y + 1)), 3):
            pieces.append(set(piece))

    @lru_cache(None)
    def fill(todo):
        if not todo:
            return 1
        nextcell = min(todo, key=lambda x: x[::-1])
        return sum(fill(todo - p) for p in pieces if nextcell in p and p <= todo)

    return fill(cells)


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (706, 715, 731, 732, 745):
        got = want = objects(t, n, fn, *args)
    elif n == 701:
        p = tree(a)
        values = [q.val for q in nodes(p)]
        result = fn(p, args[1])
        t.assertEqual([q.val for q in nodes(result, "in")], sorted(values + [args[1]]))
        if expected is not None:
            t.assertEqual(
                sorted(x for x in expected if x is not None), sorted(values + [args[1]])
            )
        return
    elif n == 783:
        p = tree(a)
        want = min(abs(x.val - y.val) for x, y in combinations(nodes(p), 2))
        got = fn(p)
    elif n in (736, 770) and not public:
        got = fn(*args[:-1])
        want = args[-1]
    else:
        got = fn(*deepcopy(args))
        if n == 704:
            want = a.index(args[1]) if args[1] in a else -1
        elif n == 709:
            want = "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in a)
        elif n == 712:
            score = lambda v: sum(map(ord, v))
            shared = max(map(score, set(subsets(a)) & set(subsets(args[1]))))
            want = score(a) + score(args[1]) - 2 * shared
        elif n == 714:

            @lru_cache(None)
            def profit(start):
                return max(
                    [0]
                    + [
                        a[j] - a[i] - args[1] + profit(j + 1)
                        for i, j in combinations(range(start, len(a)), 2)
                    ]
                )

            want = profit(0)
        elif n == 717:
            pos = 0
            while pos < len(a) - 1:
                pos += 1 + a[pos]
            want = pos == len(a) - 1
        elif n == 718:
            v = args[1]
            sub = {
                tuple(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1)
            }
            want = max(
                (
                    j - i
                    for i in range(len(v))
                    for j in range(i + 1, len(v) + 1)
                    if tuple(v[i:j]) in sub
                ),
                default=0,
            )
        elif n == 719:
            want = sorted(abs(x - y) for x, y in combinations(a, 2))[args[1] - 1]
        elif n == 720:
            want = min(
                (w for w in a if all(w[:i] in a for i in range(1, len(w)))),
                key=lambda s: (-len(s), s),
                default="",
            )
        elif n == 722:
            want = no_comments(a)
        elif n == 726:
            want = atoms(a)
        elif n == 728:
            want = [
                x
                for x in range(a, args[1] + 1)
                if "0" not in str(x) and all(x % int(c) == 0 for c in str(x))
            ]
        elif n == 730:
            if len(a) > 14:

                @lru_cache(None)
                def pal(l, r):
                    value = 0
                    for c in "abcd":
                        i = a.find(c, l, r)
                        if i < 0:
                            continue
                        j = a.rfind(c, l, r)
                        value += 1 if i == j else 2 + pal(i + 1, j)
                    return value % (10**9 + 7)

                want = pal(0, len(a))
            else:
                want = len({v for v in subsets(a) if v and v == v[::-1]})
        elif n == 733:
            _, i, j, color = args
            old = a[i][j]
            group = {(i, j)}
            while True:
                more = {
                    (x, y)
                    for x, row in enumerate(a)
                    for y, z in enumerate(row)
                    if z == old and any((x + u, y + v) in group for u, v in DIRS)
                }
                if not more - group:
                    break
                group |= more
            for x, y in group:
                a[x][y] = color
            want = a
        elif n in (736, 770):
            want = expected
        elif n == 738:
            want = next(x for x in range(a, -1, -1) if sorted(str(x)) == list(str(x)))
        elif n == 740:
            freq = Counter(a)
            want = max(
                sum(x * freq[x] for x in s)
                for s in subsets(freq)
                if all(x + 1 not in s for x in s)
            )
        elif n == 741:
            want = cherries(a)
        elif n == 743:
            m = args[1]
            dist = [[0 if i == j else math.inf for i in range(m)] for j in range(m)]
            for x, y, c in a:
                dist[x - 1][y - 1] = c
            for k, i, j in product(range(m), repeat=3):
                dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
            want = max(dist[args[2] - 1])
            if want == math.inf:
                want = -1
        elif n == 744:
            want = min((c for c in a if c > args[1]), default=a[0])
        elif n == 747:
            want = next(
                (
                    i
                    for i, v in enumerate(a)
                    if all(j == i or v >= 2 * x for j, x in enumerate(a))
                ),
                -1,
            )
        elif n == 748:
            need = Counter(x for x in a.lower() if x.isalpha())
            want = min((w for w in args[1] if not need - Counter(w)), key=len)
        elif n == 749:
            want = region_count(a)
        elif n == 753:
            t.assertEqual(len(got), args[1] ** a + a - 1)
            t.assertEqual(
                {got[i : i + a] for i in range(len(got) - a + 1)},
                set(map("".join, product("0123456789"[: args[1]], repeat=a))),
            )
            return
        elif n == 754:
            reachable = {0}
            want = 0
            while a not in reachable:
                want += 1
                reachable = {v + d for v in reachable for d in (want, -want)}
        elif n == 756:
            layers = {a}
            while layers and len(next(iter(layers))) > 1:
                nextlevel = set()
                for row in layers:
                    nextlevel.update(
                        "".join(p)
                        for p in product(
                            *[
                                [s[2] for s in args[1] if s[:2] == row[i : i + 2]]
                                for i in range(len(row) - 1)
                            ]
                        )
                    )
                layers = nextlevel
            want = bool(layers)
        elif n == 757:
            want = next(
                len(s)
                for s in subsets(range(min(x for x, y in a), 1 + max(y for x, y in a)))
                if all(sum(x <= z <= y for z in s) >= 2 for x, y in a)
            )
        elif n == 761:
            want = swaps(a)
        elif n == 762:

            def prime(x):
                return x > 1 and all(x % i for i in range(2, x))

            want = sum(prime(bin(i).count("1")) for i in range(a, args[1] + 1))

        elif n == 764:
            cells = set(product(range(a), repeat=2)) - set(map(tuple, args[1]))
            want = 0
            for x, y in cells:
                r = 1
                while all((x + r * i, y + r * j) in cells for i, j in DIRS):
                    r += 1
                want = max(want, r)
        elif n == 765:
            components = [{x // 2, y // 2} for x, y in zip(a[::2], a[1::2])]
            groups = []
            for group in components:
                rest = []
                for w in groups:
                    if w & group:
                        group |= w
                    else:
                        rest.append(w)
                groups = rest + [group]
            want = len(a) // 2 - len(groups)
        elif n == 766:
            d = defaultdict(set)
            for i, row in enumerate(a):
                for j, c in enumerate(row):
                    d[i - j].add(c)
            want = all(len(v) == 1 for v in d.values())
        elif n == 767:
            if max(Counter(a).values()) > (len(a) + 1) // 2:
                t.assertEqual(got, "")
            else:
                t.assertEqual(Counter(a), Counter(got))
                t.assertTrue(all(x != y for x, y in zip(got, got[1:])))
            return
        elif n in (768, 769):
            want = sum(sorted(a[:i]) == sorted(a)[:i] for i in range(1, len(a) + 1))
        elif n == 771:
            want = sum(args[1].count(c) for c in a)
        elif n == 773:
            want = puzzle().get(tuple(sum(a, [])), -1)
        elif n == 775:
            want = sum(x > y for x, y in combinations(a, 2)) == sum(
                x > y for x, y in zip(a, a[1:])
            )
        elif n == 777:
            seen = {a}
            q = [a]
            for s in q:
                for i in range(len(s) - 1):
                    if s[i : i + 2] in ("XL", "RX"):
                        z = s[:i] + s[i + 1] + s[i] + s[i + 2 :]
                        if z not in seen:
                            seen.add(z)
                            q.append(z)
            want = args[1] in seen
        elif n == 778:
            size = len(a)
            for want in range(size * size):
                if a[0][0] > want:
                    continue
                reached = {(0, 0)}
                queue = [(0, 0)]
                for i, j in queue:
                    for u, v in DIRS:
                        x, y = i + u, j + v
                        if (
                            0 <= x < size
                            and 0 <= y < size
                            and (x, y) not in reached
                            and a[x][y] <= want
                        ):
                            reached.add((x, y))
                            queue.append((x, y))
                if (size - 1, size - 1) in reached:
                    break
        elif n == 779:
            word = "0"
            for _ in range(a - 1):
                word = "".join("01" if c == "0" else "10" for c in word)
            want = int(word[args[1] - 1])
        elif n == 780:
            x, y, p, q = args
            todo = [(x, y)]
            for i, j in todo:
                if i + j <= p:
                    todo.append((i + j, j))
                if i + j <= q:
                    todo.append((i, i + j))
            want = (p, q) in todo
        elif n == 781:
            available = Counter()
            want = 0
            for x in a:
                if not available[x]:
                    want += x + 1
                    available[x] = x + 1
                available[x] -= 1
        elif n == 782:
            want = chessboard(a)
        elif n == 786:
            f = sorted(Fraction(x, y) for x, y in combinations(a, 2))[args[1] - 1]
            want = [f.numerator, f.denominator]
        elif n == 787:
            size, flights, src, dst, k = args

            @lru_cache(None)
            def fare(node, left):
                if node == dst:
                    return 0
                if not left:
                    return math.inf
                return min(
                    [math.inf]
                    + [w + fare(v, left - 1) for u, v, w in flights if u == node]
                )

            want = fare(src, k + 1)
            if want == math.inf:
                want = -1
        elif n == 788:
            trans = str.maketrans("0125689", "0152986")
            want = sum(
                not set(s) & set("347") and s.translate(trans) != s
                for s in map(str, range(1, a + 1))
            )
        elif n == 789:
            dest = args[1]
            distance = lambda p: sum(abs(i - j) for i, j in zip(p, dest))
            want = distance((0, 0)) < min(map(distance, a))
        elif n == 790:
            want = tilings(a)
        elif n == 791:
            t.assertEqual(Counter(got), Counter(args[1]))
            t.assertEqual(
                "".join(c for c in got if c in a),
                "".join(c * args[1].count(c) for c in a),
            )
            return
        elif n == 792:
            possible = {"".join(p) for p in subsets(a)}
            want = sum(w in possible for w in args[1])
        elif n == 793:
            all_values = [str(math.factorial(i)) for i in range(5 * a + 6)]
            want = sum(len(v) - len(v.rstrip("0")) == a for v in all_values)
        elif n == 794:
            want = "".join(a) in games()
        elif n == 795:
            want = sum(
                args[1] <= max(a[i:j]) <= args[2]
                for i in range(len(a))
                for j in range(i + 1, len(a) + 1)
            )
        elif n == 796:
            want = any(a[i:] + a[:i] == args[1] for i in range(len(a)))
        elif n == 798:
            want = max(
                range(len(a)),
                key=lambda i: sum(x <= j for j, x in enumerate(a[i:] + a[:i])),
            )
        else:
            raise AssertionError(n)
    t.assertEqual(got, want, args)
    if expected is not None:
        t.assertEqual(got, expected)


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def seq(k, a=0, b=5):
        return [ri(a, b) for _ in range(k)]

    def word(k, letters="abc"):
        return "".join(r.choices(letters, k=k))

    if n == 722:
        for a in [
            ["/*/x*/"],
            ["//abc"],
            ["/*", "*/x"],
            ["a/**/b/**/c"],
            ["a//x", "b"],
            ["a/*xyz", "//bc", "z*/ + /*x*/y"],
            ["// /*", "/**/", "/*//**/a"],
            ["a/*", "*/", "/*foo*/b"],
        ]:
            yield [a]
        return
    if n == 790:
        for i in range(1, 13):
            yield [i]
        return
    if n == 753:
        for i in range(1, 5):
            for k in range(1, 11):
                if k**i <= 4096:
                    yield [i, k]
        return
    if n == 761:
        for l in (2, 4, 6, 8):
            for p in product("01", repeat=l):
                s = "".join(p)
                if special(s):
                    yield [s]
        return
    if n == 794:
        samples = sorted(games())
        for s in r.sample(samples, 120):
            yield [[s[:3], s[3:6], s[6:]]]
    for _ in range(45):
        k = ri(1, 8)
        if n == 701:
            yield [random_bst(r, k - 1), ri(-9, 0)]
        elif n == 704:
            a = sorted(r.sample(range(-8, 9), k))
            yield [a, r.choice(a + [ri(-12, 12)])]
        elif n in (706, 715, 731, 732, 745):
            cls = {
                706: "MyHashMap",
                715: "RangeModule",
                731: "MyCalendarTwo",
                732: "MyCalendarThree",
                745: "WordFilter",
            }[n]
            ops = [cls]
            vals = [[[word(ri(1, 7)) for _ in range(k)]]] if n == 745 else [[]]
            for _ in range(55):
                if n == 706:
                    f = r.choice(["put", "get", "get", "remove"])
                    ops.append(f)
                    vals.append(
                        [r.choice([0, 1, 255, 256, 257, 1000000])]
                        + ([ri(0, 10**6)] if f == "put" else [])
                    )
                elif n == 745:
                    w = r.choice(vals[0][0])
                    ops.append("f")
                    vals.append(
                        [
                            w[: ri(1, len(w))],
                            w[-ri(1, len(w)) :] if r.randrange(2) else word(3),
                        ]
                    )
                else:
                    ops.append(
                        r.choice(["addRange", "queryRange", "removeRange"])
                        if n == 715
                        else "book"
                    )
                    vals.append(sorted(r.sample(range(1, 32), 2)))
            yield [ops, vals]
        elif n == 709:
            yield [word(k, string.ascii_letters + string.digits + string.punctuation)]
        elif n == 712:
            yield [word(k), word(ri(1, 8))]
        elif n == 714:
            yield [seq(k, 1, 10), ri(0, 5)]
        elif n == 717:
            yield [seq(k, 0, 1) + [0]]
        elif n == 718:
            yield [seq(k, 0, 2), seq(ri(1, 10), 0, 2)]
        elif n == 719:
            yield [seq(k + 1), ri(1, k * (k + 1) // 2)]
        elif n == 720:
            yield [[word(ri(1, 5)) for _ in range(k + 5)]]
        elif n == 726:
            yield [f"Mg{ri(2, 55)}(C(AlH{ri(2, 9)}){ri(2, 9)}Cl){ri(2, 9)}O"]
        elif n == 728:
            yield [k, k + ri(10, 100)]
        elif n == 730:
            yield [word(k + 2, "abcd")]
        elif n == 733:
            h = ri(1, 6)
            yield [
                [seq(k, 0, 2) for _ in range(h)],
                r.randrange(h),
                r.randrange(k),
                ri(0, 3),
            ]
        elif n == 736:
            x, y, z = seq(3, -5, 5)
            yield [f"(let x {x} y {y} (add (let x {z} (mult x y)) x))", y * z + x]
            yield [f"(let x {x} x (add x {y}) x)", x + y]
        elif n == 738:
            yield [ri(0, 2000)]
        elif n == 740:
            yield [seq(k, 1, 8)]
        elif n == 741:
            m = ri(1, 5)
            a = [[r.choice([-1, 0, 1, 1, 1]) for _ in range(m)] for _ in range(m)]
            a[0][0], a[-1][-1] = ri(0, 1), ri(0, 1)
            yield [a]
        elif n in (743, 787):
            m = min(k + 1, 6)
            edges = [
                [u, v, ri(1, 20)]
                for u, v in permutations(range(m), 2)
                if r.randrange(2)
            ] or [[0, 1, 3]]
            x, y = r.sample(range(m), 2)
            if n == 743:
                yield [[[u + 1, v + 1, c] for u, v, c in edges], m, x + 1]
            else:
                yield [m, edges, x, y, r.randrange(m)]
        elif n == 744:
            yield [sorted(word(k) + "ac"), word(1, "abcd")]
        elif n == 747:
            yield [r.sample(range(30), k + 1)]
        elif n == 748:
            license = word(k, "aBC 22")
            yield [
                license,
                [word(ri(1, 9)) for _ in range(k)]
                + ["".join(c for c in license.lower() if c.isalpha()) + "a"],
            ]
        elif n == 749:
            h = ri(1, 6)
            a = [[0] * k for _ in range(h)]
            a[r.randrange(h)][r.randrange(k)] = 1
            yield [a]
        elif n == 754:
            yield [r.choice([-1, 1]) * ri(1, 60)]
        elif n == 756:
            yield [
                word(ri(2, 5), "ABC"),
                r.sample(["".join(p) for p in product("ABC", repeat=3)], ri(1, 22)),
            ]
        elif n == 757:
            yield [[sorted(r.sample(range(9), 2)) for _ in range(k)]]
        elif n == 762:
            yield [k, k + ri(1, 100)]
        elif n == 764:
            yield [
                k,
                [
                    list(p)
                    for p in r.sample(list(product(range(k), repeat=2)), ri(1, k * k))
                ],
            ]
        elif n == 765:
            yield [r.sample(range(2 * k + 2), 2 * k + 2)]
        elif n == 766:
            yield [[seq(k, 0, 2) for _ in range(ri(1, 5))]]
        elif n == 767:
            yield [word(k)]
        elif n == 768:
            yield [seq(k)]
        elif n in (769, 775):
            yield [r.sample(range(k), k)]
        elif n == 770:
            u, v = seq(2, 1, 7)
            yield [
                f"(x + {u}) * (x - {v})",
                [],
                [],
                ["1*x*x"] + ([f"{u - v}*x"] if u != v else []) + [str(-u * v)],
            ]
            yield [
                f"(x + x) * (abc - {u})",
                ["x"],
                [v],
                [f"{2 * v}*abc", str(-2 * v * u)],
            ]
        elif n == 771:
            yield ["".join(r.sample("aAbBcC", ri(1, 6))), word(k, "aAbBcC")]
        elif n == 773:
            a = r.sample(range(6), 6)
            yield [[a[:3], a[3:]]]
        elif n == 777:
            a = word(k, "XLR")
            yield [
                a,
                r.choice(
                    [word(k, "XLR"), a, a.replace("XL", "LX").replace("RX", "XR")]
                ),
            ]
        elif n == 778:
            m = ri(1, 5)
            a = r.sample(range(m * m), m * m)
            yield [[a[i : i + m] for i in range(0, m * m, m)]]
        elif n == 779:
            yield [k, ri(1, 1 << (k - 1))]
        elif n == 780:
            yield [ri(1, 7), ri(1, 7), ri(1, 30), ri(1, 30)]
        elif n == 781:
            yield [seq(k)]
        elif n == 782:
            size = ri(2, 4)
            rows = r.sample(range(size), size)
            cols = r.sample(range(size), size)
            yield [
                [[(i + j) % 2 for i in rows] for j in cols]
                if r.randrange(2)
                else [seq(size, 0, 1) for _ in range(size)]
            ]
        elif n == 783:
            yield [random_bst(r, k + 1)]
        elif n == 786:
            yield [
                [1] + sorted(r.sample([2, 3, 5, 7, 11, 13, 17, 19, 23, 29], k)),
                ri(1, k * (k + 1) // 2),
            ]
        elif n == 788:
            yield [ri(1, 2000)]
        elif n == 789:
            yield [[seq(2, -3, 3) for _ in range(k)], seq(2, -5, 5)]
        elif n == 791:
            yield ["".join(r.sample("abcde", ri(1, 5))), word(k, "abcde")]
        elif n == 792:
            yield [word(k), [word(ri(1, 6)) for _ in range(k + 1)]]
        elif n == 793:
            yield [ri(0, 50)]
        elif n == 794:
            yield [[word(3, "XO ") for _ in range(3)]]
        elif n == 795:
            yield [seq(k), *sorted(seq(2))]
        elif n == 796:
            a = word(k)
            j = r.randrange(k)
            yield [a, r.choice([a[j:] + a[:j], word(k)])]
        elif n == 798:
            yield [seq(k, 0, k - 1)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        701,
        704,
        706,
        709,
        712,
        714,
        715,
        717,
        718,
        719,
        720,
        722,
        726,
        728,
        730,
        731,
        732,
        733,
        736,
        738,
        740,
        741,
        743,
        744,
        745,
        747,
        748,
        749,
        753,
        754,
        756,
        757,
        761,
        762,
        764,
        765,
        766,
        767,
        768,
        769,
        770,
        771,
        773,
        775,
        777,
        778,
        779,
        780,
        781,
        782,
        783,
        786,
        787,
        788,
        789,
        790,
        791,
        792,
        793,
        794,
        795,
        796,
        798,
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
