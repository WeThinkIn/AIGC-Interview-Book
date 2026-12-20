"""Differential tests for grouping, construction, updates, trees and path queries."""

import sys
import re
import random
import unittest
from pathlib import Path
from copy import deepcopy
from collections import Counter
from itertools import combinations, permutations, groupby
from functools import cache

from local_batch import Batch
from test_hot100 import TreeNode, nodes, tree
from test_core import serialize
from test_lcr_a import random_bst
from test_lcr_b import get_paths

BATCH = Batch("sequences", dict(TreeNode=TreeNode))


def paths_valid(g):
    h, w = len(g), len(g[0])
    match = {
        (-1, 0): ({2, 5, 6}, {2, 3, 4}),
        (1, 0): ({2, 3, 4}, {2, 5, 6}),
        (0, 1): ({1, 4, 6}, {1, 3, 5}),
        (0, -1): ({1, 3, 5}, {1, 4, 6}),
    }
    seen = {(0, 0)}
    q = [(0, 0)]
    for i, j in q:
        for (di, dj), (x, y) in match.items():
            p, r = i + di, j + dj
            if (
                0 <= p < h
                and 0 <= r < w
                and (p, r) not in seen
                and g[i][j] in x
                and g[p][r] in y
            ):
                seen.add((p, r))
                q.append((p, r))
    return (h - 1, w - 1) in seen


def optimal_groups(s):
    @cache
    def helper(i):
        if i == len(s):
            return 0, 0, []
        best = helper(i + 1)
        for j in range(i + 1, len(s) + 1):
            if not set(s[i:j]) & set(s[:i] + s[j:]):
                c, score, groups = helper(j)
                item = (c + 1, score - (j - i), [s[i:j]] + groups)
                if item[:2] > best[:2]:
                    best = item
        return best

    return helper(0)[2]


def objects(t, n, fn, args, expected):
    names, params = args
    obj = fn(*params[0])
    if n == 1600:
        old = params[0][0]
        lineage = {old: ()}
        dead = set()
    if n == 1797:
        duration = params[0][0]
        live = {}
    if n == 2227:
        keys, values, words = params[0]

        def enc(word):
            if any(c not in keys for c in word):
                return ""
            return "".join(values[keys.index(c)] for c in word)

    results = [None]
    for i, (op, ps) in enumerate(zip(names[1:], params[1:]), 1):
        want = None
        if n == 1600:
            if op == "birth":
                lineage[ps[1]] = lineage[ps[0]] + (i,)
            elif op == "death":
                dead.add(ps[0])
            else:
                want = sorted(set(lineage) - dead, key=lineage.get)
        elif n == 1797:
            current = ps[-1]
            live = {k: v for k, v in live.items() if v > current}
            if op == "countUnexpiredTokens":
                want = len(live)
            elif op == "generate" or ps[0] in live:
                live[ps[0]] = current + duration
        elif n == 2227:
            if op == "encrypt":
                want = enc(ps[0])
            else:
                want = sum(enc(word) == ps[0] for word in words)
        if n == 1600 and op == "getInheritanceOrder" and ps == [None]:
            # CN serializes the no-argument call with a null placeholder.
            t.assertEqual(
                next(m["params"] for m in BATCH.info[n]["methods"] if m["name"] == op),
                [],
            )
            ps = []
        got = getattr(obj, op)(*ps)
        t.assertEqual(got, want)
        results.append(got)
    if expected is not None:
        t.assertEqual(results, expected)


def merge_shapes(t, fn, groups):
    # Enumerate actual graft sequences on small input forests.
    def encode(node):
        if node:
            return (node.val, encode(node.left), encode(node.right))

    def ordered(x, lo=0, hi=50001):
        if not x:
            return True
        v, l, r = x
        return lo < v < hi and ordered(l, lo, v) and ordered(r, v, hi)

    def insert(x, node):
        if not x:
            return
        v, l, r = x
        if l is None and r is None and node[0] == v:
            yield node
        for new in insert(l, node):
            yield (v, new, r)
        for new in insert(r, node):
            yield (v, l, new)

    @cache
    def combine(items):
        if len(items) == 1:
            return {items[0]} if ordered(items[0]) else set()
        out = set()
        for i, j in permutations(range(len(items)), 2):
            remaining = tuple(z for k, z in enumerate(items) if k not in (i, j))
            for merged in insert(items[i], items[j]):
                if ordered(merged):
                    out.update(combine(remaining + (merged,)))
        return out

    trees = list(map(tree, groups))
    want = combine(tuple(map(encode, trees)))
    result = fn(trees)
    if want:
        t.assertIn(encode(result), want)
    else:
        t.assertIsNone(result)


def files(paths):
    parts = list(map(tuple, paths))
    keys = {
        p: frozenset(x[len(p) :] for x in parts if len(x) > len(p) and x[: len(p)] == p)
        for p in parts
    }
    counts = Counter(keys.values())
    deleted = {p for p, k in keys.items() if k and counts[k] > 1}
    return [
        list(p)
        for p in parts
        if not any(p[:i] in deleted for i in range(1, len(p) + 1))
    ]


def subset_sums(seq):
    return sorted(
        sum(group) for k in range(len(seq) + 1) for group in combinations(seq, k)
    )


def valid(word):
    if word[-1] in ".,!":
        word = word[:-1]
    if not word:
        return True
    parts = word.split("-")
    return len(parts) <= 2 and all(p.isalpha() and p.islower() for p in parts)


def check(t, n, fn, args, expected, public):
    a, *rest = args
    if n in (1600, 1797, 2227):
        return objects(t, n, fn, args, expected)
    if n == 1932:
        return merge_shapes(t, fn, a)
    if n in (1382, 1457, 2331):
        root = tree(a)
        before = nodes(root)
        got = fn(root)
        if n == 1382:
            t.assertEqual(
                [x.val for x in nodes(got, "in")], sorted(x.val for x in before)
            )
            t.assertCountEqual(nodes(got), before)

            def height(nd):
                if not nd:
                    return 0
                x, y = height(nd.left), height(nd.right)
                t.assertLessEqual(abs(x - y), 1)
                return max(x, y) + 1

            height(got)
        elif n == 1457:
            want = sum(
                sum(x % 2 for x in Counter(nd.val for nd in path).values()) <= 1
                for u, path in get_paths(root).items()
                if not u.left and not u.right
            )
            t.assertEqual(got, want)
        else:
            results = {}
            for nd in reversed(before):
                results[nd] = (
                    bool(nd.val)
                    if not nd.left
                    else (any if nd.val == 2 else all)(
                        [results[nd.left], results[nd.right]]
                    )
                )
            t.assertIs(got, results[root])
        return
    got = fn(*deepcopy(args))
    if n == 1391:
        t.assertIs(got, paths_valid(a))
    elif n == 1402:
        want = max(
            sum(i * v for i, v in enumerate(sorted(group), 1))
            for k in range(len(a) + 1)
            for group in combinations(a, k)
        )
        t.assertEqual(got, want)
    elif n == 1413:
        t.assertEqual(
            got,
            next(
                v
                for v in range(1, 2 + sum(map(abs, a)))
                if all(v + sum(a[:k]) >= 1 for k in range(1, len(a) + 1))
            ),
        )
    elif n == 1417:
        if abs(len(a) - 2 * sum(c.isalpha() for c in a)) > 1:
            t.assertEqual(got, "")
        else:
            t.assertCountEqual(got, a)
            t.assertTrue(all(x.isdigit() != y.isdigit() for x, y in zip(got, got[1:])))
    elif n == 1462:
        edges, queries = rest
        reach = set(map(tuple, edges))
        for k in range(a):
            for u in range(a):
                for v in range(a):
                    if (u, k) in reach and (k, v) in reach:
                        reach.add((u, v))
        t.assertEqual(got, [(u, v) in reach for u, v in queries])
    elif n == 1520:
        t.assertCountEqual(got, optimal_groups(a))
    elif n == 1540:
        b, k = rest
        need = Counter((ord(y) - ord(x)) % 26 for x, y in zip(a, b) if x != y)
        available = Counter(i % 26 for i in range(1, k + 1))
        t.assertIs(got, len(a) == len(b) and need <= available)
    elif n == 1574:
        best = min(
            j - i
            for i in range(len(a) + 1)
            for j in range(i, len(a) + 1)
            if (xs := a[:i] + a[j:]) == sorted(xs)
        )
        t.assertEqual(got, best)
    elif n == 1605:
        t.assertEqual(list(map(sum, got)), a)
        t.assertEqual(list(map(sum, zip(*got))), rest[0])
        t.assertTrue(
            all(
                len(row) == len(rest[0]) and all(type(v) is int and v >= 0 for v in row)
                for row in got
            )
        )
    elif n == 1606:
        avail = [0] * a
        count = [0] * a
        for i, (ts, d) in enumerate(zip(*rest)):
            for x in range(i, i + a):
                j = x % a
                if avail[j] <= ts:
                    avail[j] = ts + d
                    count[j] += 1
                    break
        t.assertCountEqual(got, [i for i, v in enumerate(count) if v == max(count)])
    elif n == 1805:
        t.assertEqual(got, len({int(s) for s in re.split("[a-z]+", a) if s}))
    elif n == 1839:
        best = max(
            (
                j - i
                for i in range(len(a))
                for j in range(i + 1, len(a) + 1)
                if re.fullmatch("a+e+i+o+u+", a[i:j])
            ),
            default=0,
        )
        t.assertEqual(got, best)
    elif n == 1848:
        target, i = rest
        t.assertEqual(got, min(abs(i - j) for j, v in enumerate(a) if v == target))
    elif n == 1871:
        l, r = rest
        reachable = {0}
        for i, ch in enumerate(a):
            if ch == "0" and any(j in reachable for j in range(i - r, i - l + 1)):
                reachable.add(i)
        t.assertIs(got, len(a) - 1 in reachable)
    elif n == 1946:
        digits = "".join(str(rest[0][int(c)]) for c in a)
        t.assertEqual(
            got,
            max(
                a[:i] + digits[i:j] + a[j:]
                for i in range(len(a) + 1)
                for j in range(i, len(a) + 1)
            ),
        )
    elif n == 1948:
        t.assertCountEqual(got, files(a))
    elif n == 1957:
        t.assertEqual(got, "".join(c * min(2, len(list(it))) for c, it in groupby(a)))
    elif n == 1968:
        t.assertCountEqual(got, a)
        t.assertTrue(all(x + z != 2 * y for x, y, z in zip(got, got[1:], got[2:])))
    elif n == 1980:
        t.assertEqual(len(got), len(a))
        t.assertTrue(set(got) <= {"0", "1"})
        t.assertNotIn(got, a)
    elif n == 1982:
        t.assertEqual(len(got), a)
        t.assertEqual(subset_sums(got), sorted(rest[0]))
    elif n == 2000:
        first = a.index(rest[0]) + 1 if rest[0] in a else 0
        t.assertEqual(got, "".join(reversed(a[:first])) + a[first:])
    elif n == 2028:
        mean, count = rest
        total = mean * (len(a) + count)
        if sum(a) + count <= total <= sum(a) + 6 * count:
            t.assertEqual(len(got), count)
            t.assertEqual(sum(a) + sum(got), total)
            t.assertTrue(all(type(x) is int and 1 <= x <= 6 for x in got))
        else:
            t.assertEqual(got, [])
    elif n == 2032:
        t.assertCountEqual(
            got, [x for x in set(sum(args, [])) if sum(x in seq for seq in args) >= 2]
        )
    elif n == 2047:
        t.assertEqual(got, sum(map(valid, a.split())))
    elif n == 2167:
        t.assertEqual(
            got,
            min(
                i + len(a) - j + 2 * a[i:j].count("1")
                for i in range(len(a) + 1)
                for j in range(i, len(a) + 1)
            ),
        )
    elif n == 2178:
        if a % 2:
            t.assertEqual(got, [])
        else:
            t.assertEqual(sum(got), a)
            t.assertTrue(all(x > 0 and x % 2 == 0 for x in got))
            t.assertEqual(len(set(got)), len(got))
            t.assertGreater((len(got) + 1) * (len(got) + 2), a)
    elif n == 2185:
        t.assertEqual(got, sum(x[: len(rest[0])] == rest[0] for x in a))
    elif n == 2186:
        x, y = map(Counter, args)
        t.assertEqual(got, (x - y).total() + (y - x).total())
    elif n == 2213:
        seq = list(a)
        want = []
        for ch, i in zip(*rest):
            seq[i] = ch
            want.append(max(len(list(it)) for _, it in groupby(seq)))
        t.assertEqual(got, want)
    elif n == 2264:
        t.assertEqual(
            got,
            max(
                (
                    a[i : i + 3]
                    for i in range(len(a) - 2)
                    if len(set(a[i : i + 3])) == 1
                ),
                default="",
            ),
        )
    elif n == 2309:
        t.assertEqual(
            got, max((c for c in a if c.isupper() and c.lower() in a), default="")
        )
    else:
        raise AssertionError(n)


def generate(n):
    r = random.Random(n)
    ri = r.randint
    if n == 1540:
        yield ["a", "bb", 10]
    if n == 1932:
        yield [[[2, 1, 3], [1], [3]]]
    if n == 2047:
        yield ["a- -a ! - a,b !abc xy-z! a-b-c . ,"]
    if n == 2213:
        yield ["a", "abba", [0] * 4]
    if n == 2178:
        yield [10**8]
    for _ in range(65):
        size = ri(1, 10)
        seq = r.choices(range(8), k=size)

        def word(k, chars="abcd"):
            return "".join(r.choices(chars, k=k))

        if n == 1382:
            yield [random_bst(r, size)]
        elif n == 1391:
            yield [[r.choices(range(1, 7), k=size) for i in range(ri(1, 8))]]
        elif n == 1402:
            yield [r.choices(range(-9, 10), k=size)]
        elif n == 1413:
            yield [r.choices(range(-50, 50), k=size)]
        elif n == 1417:
            yield [word(size, "abc012")]
        elif n == 1457:
            yield [[x + 1 for x in seq]]
        elif n == 1462:
            m = size + 1
            order = r.sample(range(m), m)
            edges = [list(pair) for pair in combinations(order, 2) if ri(0, 3) == 0]
            queries = [r.sample(range(m), 2) for i in range(20)]
            yield [m, edges, queries]
        elif n == 1520:
            yield [word(size)]
        elif n == 1540:
            yield [word(size), word(size), ri(0, 45)]
        elif n == 1574:
            yield [seq]
        elif n == 1600:
            names = ["ThroneInheritance"]
            params = [["king"]]
            live = ["king"]
            for i in range(40):
                if len(live) > 2 and ri(0, 4) == 0:
                    x = r.choice(live)
                    live.remove(x)
                    names.append("death")
                    params.append([x])
                else:
                    child = "royal" + chr(97 + i // 26) + chr(97 + i % 26)
                    names.append("birth")
                    params.append([r.choice(live), child])
                    live.append(child)
                if ri(0, 3) == 0:
                    names.append("getInheritanceOrder")
                    params.append([])
            yield [names + ["getInheritanceOrder"], params + [[]]]
        elif n == 1605:
            table = [r.choices(range(6), k=size) for i in range(ri(1, 7))]
            yield [list(map(sum, table)), list(map(sum, zip(*table)))]
        elif n == 1606:
            arrival = sorted(r.sample(range(1, 70), 35))
            yield [size, arrival, [ri(1, 16) for _ in arrival]]
        elif n == 1797:
            names = ["AuthenticationManager"]
            params = [[ri(1, 20)]]
            ids = []
            for i in range(1, 60):
                op = r.choice(["generate", "renew", "countUnexpiredTokens"])
                if op == "generate":
                    token = chr(97 + i // 26) + chr(97 + i % 26)
                    ids.append(token)
                elif op == "renew":
                    token = r.choice(ids + ["abs"])
                names.append(op)
                params.append([i] if op == "countUnexpiredTokens" else [token, i])
            yield [names, params]
        elif n == 1805:
            yield [word(50, "abc000112234")]
        elif n == 1839:
            yield [word(15, "aeiou") + "aaeiou"]
        elif n == 1848:
            yield [seq, r.choice(seq), ri(0, size - 1)]
        elif n == 1871:
            x = ri(1, size)
            yield ["0" + word(size, "01"), x, ri(x, size)]
        elif n == 1932:
            forest = []
            for num in r.sample(range(1, 8), ri(1, 5)):
                lo = ri(1, num - 1) if num > 1 and ri(0, 1) else None
                hi = ri(num + 1, 9) if ri(0, 1) else None
                vals = [num, lo, hi]
                while vals[-1] is None:
                    vals.pop()
                forest.append(vals)
            yield [forest]
        elif n == 1946:
            yield [word(size, "0123456789"), r.choices(range(10), k=10)]
        elif n == 1948:
            items = set()
            for i in range(16):
                path = word(ri(1, 4))
                for j in range(1, len(path) + 1):
                    items.add(path[:j])
            yield [list(map(list, sorted(items)))]
        elif n == 1957:
            yield [word(60, "aab")]
        elif n == 1968:
            yield [r.sample(range(200), size + 2)]
        elif n == 1980:
            yield [
                [
                    format(x, "0" + str(size) + "b")
                    for x in r.sample(range(1 << size), size)
                ]
            ]
        elif n == 1982:
            sums = subset_sums(r.choices(range(-6, 7), k=size))
            r.shuffle(sums)
            yield [size, sums]
        elif n == 2000:
            yield [word(size), word(1)]
        elif n == 2028:
            yield [r.choices(range(1, 7), k=size), ri(1, 6), ri(1, 12)]
        elif n == 2032:
            yield [r.choices(range(1, 14), k=size) for _ in range(3)]
        elif n == 2047:
            yield [word(130, " a b    c0..,!-- ")]
        elif n == 2167:
            yield [word(20, "011")]
        elif n == 2178:
            yield [ri(1, 10000)]
        elif n == 2185:
            yield [[word(ri(1, 10)) for _ in range(12)], word(ri(1, 3))]
        elif n == 2186:
            yield [word(size), word(ri(1, 15))]
        elif n == 2213:
            yield [word(size), word(40), r.choices(range(size), k=40)]
        elif n == 2227:
            values = [word(2, "ab") for i in range(3)]
            words = sorted({word(ri(1, 5)) for _ in range(12)})
            yield [
                ["Encrypter", "encrypt", "encrypt", "decrypt", "decrypt"],
                [
                    [list("abc"), values, words],
                    [word(5, "abc")],
                    ["d"],
                    [values[0]],
                    [values[1] + values[0]],
                ],
            ]
        elif n == 2264:
            yield [word(45, "001233")]
        elif n == 2309:
            yield [word(size, "aAbBCcdE")]
        elif n == 2331:

            def boolean(d):
                if not d or ri(0, 3) == 0:
                    return TreeNode(ri(0, 1))
                return TreeNode(ri(2, 3), boolean(d - 1), boolean(d - 1))

            yield [serialize(boolean(5))]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        1382,
        1391,
        1402,
        1413,
        1417,
        1457,
        1462,
        1520,
        1540,
        1574,
        1600,
        1605,
        1606,
        1797,
        1805,
        1839,
        1848,
        1871,
        1932,
        1946,
        1948,
        1957,
        1968,
        1980,
        1982,
        2000,
        2028,
        2032,
        2047,
        2167,
        2178,
        2185,
        2186,
        2213,
        2227,
        2264,
        2309,
        2331,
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
