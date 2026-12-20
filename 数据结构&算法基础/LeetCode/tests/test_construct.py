"""Independent oracles for interactive problems and construction tasks."""

import math
import sys
import unittest
import random
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations, permutations, product, groupby
from pathlib import Path
from types import SimpleNamespace

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode
from test_core import serialize
from test_lcr_a import random_bst, verify_struct, generate as lcr_a_gen
from test_lcr_b import get_paths

BATCH = Batch("construct", dict(TreeNode=TreeNode))


def interactive(t, n, fn, args):
    if n == 843:
        secret, words, maximum = args
        guesses = []

        def guess(word):
            t.assertIn(word, words)
            guesses.append(word)
            t.assertLessEqual(len(guesses), maximum)
            return sum(a == b for a, b in zip(word, secret))

        fn(words, SimpleNamespace(guess=guess))
        t.assertEqual(guesses[-1], secret)
    if n == 1095:
        arr, target = args
        calls = []

        def get(i):
            t.assertIn(i, range(len(arr)))
            calls.append(i)
            t.assertLessEqual(len(calls), 100)
            return arr[i]

        t.assertEqual(
            fn(target, SimpleNamespace(get=get, length=lambda: len(arr))),
            arr.index(target) if target in arr else -1,
        )
    if n == 1237:
        kind, z = args
        evaluate = {
            1: lambda x, y: x + y,
            2: lambda x, y: x * y,
            3: lambda x, y: x * x + 3 * y,
            4: lambda x, y: 3 * x + y * y,
            5: lambda x, y: x + y - 1,
        }[kind]
        calls = []

        def f(x, y):
            calls.append(1)
            t.assertTrue(1 <= x <= 1000 and 1 <= y <= 1000)
            return evaluate(x, y)

        got = fn(SimpleNamespace(f=f), z)
        t.assertCountEqual(
            got,
            [
                [x, y]
                for x in range(1, z + 1)
                for y in range(1, z + 1)
                if evaluate(x, y) == z
            ],
        )
        t.assertLessEqual(len(calls), 2 * z)


def tree_checks(t, n, fn, args, expected):
    a, *more = args
    if n == 919:
        return verify_struct(t, 43, fn, args, expected)
    if n == 894:
        forest = fn(a)
        k = a // 2
        t.assertEqual(len(forest), math.comb(2 * k, k) // (k + 1) if a % 2 else 0)
        seen = set()
        for root in forest:
            items = nodes(root)
            t.assertEqual(len(items), a)
            t.assertEqual(len(set(items)), a)
            t.assertTrue(set(items).isdisjoint(seen))
            seen.update(items)
            t.assertTrue(
                all(x.val == 0 and bool(x.left) == bool(x.right) for x in items)
            )
        keys = [tuple(serialize(r)) for r in forest]
        t.assertEqual(len(set(keys)), len(keys))
        if expected is not None:
            t.assertCountEqual(keys, list(map(tuple, expected)))
        return
    if n == 1261:
        data = more[0]
        root = tree(data[0][0])
        paths = get_paths(root)
        labels = {}
        for nd, path in paths.items():
            v = 1
            for x, y in zip(path, path[1:]):
                v = 2 * v + (x.right is y)
            labels[nd] = v - 1
        obj = fn(root)
        t.assertEqual({x: x.val for x in nodes(root)}, labels)
        out = [None]
        for q in data[1:]:
            answer = obj.find(*q)
            t.assertIs(answer, q[0] in labels.values())
            out.append(answer)
        if expected is not None:
            t.assertEqual(out, expected)
        return
    root = tree(a)
    paths = get_paths(root)
    if n == 863:
        val, k = more
        target = next(x for x in paths if x.val == val)
        want = [
            x.val
            for x, path in paths.items()
            if len(set(path) ^ set(paths[target])) == k
        ]
        t.assertCountEqual(fn(root, target, k), want)
    elif n == 1110:
        deleted = set(more[0])
        keep = {x for x in paths if x.val not in deleted}
        connections = {
            x: tuple(v if v in keep else None for v in (x.left, x.right)) for x in keep
        }
        heads = {x for x in keep if len(paths[x]) == 1 or paths[x][-2] not in keep}
        got = fn(root, more[0])
        t.assertCountEqual(got, heads)
        t.assertCountEqual([y for x in got for y in nodes(x)], keep)
        t.assertTrue(all((x.left, x.right) == connections[x] for x in keep))
        if expected is not None:
            t.assertCountEqual(list(map(serialize, got)), expected)
    elif n == 1379:
        clone = tree(a)
        ix = next(i for i, x in enumerate(paths) if x.val == more[0])
        target = nodes(root)[ix]
        ref = nodes(clone)[ix]
        t.assertIs(fn(root, clone, target), ref)
        t.assertEqual(serialize(root), a)
        t.assertEqual(serialize(clone), a)
        for x in nodes(root) + nodes(clone):
            x.val = 0
        t.assertIs(fn(root, clone, target), ref)


def valid_stamp(stamp, target):
    visible = set(range(len(target)))
    while visible:
        before = len(visible)
        for i in range(len(target) - len(stamp) + 1):
            if all(
                i + j not in visible or target[i + j] == c for j, c in enumerate(stamp)
            ):
                visible.difference_update(range(i, i + len(stamp)))
        if len(visible) == before:
            return False
    return True


def bracket_depth(t, s):
    score = level = 0
    for ch in s:
        level += 1 if ch == "(" else -1
        score = max(score, level)
        t.assertGreaterEqual(level, 0)
    t.assertEqual(level, 0)
    return score


def valid_order(order, n, m, group, deps):
    if sorted(order) != list(range(n)):
        return False
    assigned = defaultdict(list)
    pos = {v: i for i, v in enumerate(order)}
    for i, v in enumerate(order):
        if any(pos[x] >= i for x in deps[v]):
            return False
        if group[v] != -1:
            assigned[group[v]].append(i)
    return all(xs[-1] - xs[0] + 1 == len(xs) for xs in assigned.values())


def validate_path(t, text, commands):
    diff = {"U": -5, "D": 5, "R": 1, "L": -1}
    pos = cost = 0
    out = []
    for command in commands:
        if command == "!":
            out.append(chr(pos + 97))
            continue
        old = pos
        pos += diff[command]
        if command in "LR":
            t.assertEqual(old // 5, pos // 5)
        t.assertIn(pos, range(26))
    t.assertEqual("".join(out), text)
    prev = 0
    for c in text:
        key = ord(c) - 97
        cost += abs(key // 5 - prev // 5) + abs(key % 5 - prev % 5) + 1
        prev = key
    t.assertEqual(len(commands), cost)


def all_paths(board):
    results = []

    def visit(i, j, total):
        if i < 0 or j < 0 or board[i][j] == "X":
            return
        v = board[i][j]
        if v == "E":
            results.append(total)
            return
        if v != "S":
            total += int(v)
        visit(i - 1, j, total)
        visit(i, j - 1, total)
        visit(i - 1, j - 1, total)

    visit(len(board) - 1, len(board) - 1, 0)
    best = max(results, default=0)
    return [best, results.count(best)]


def exam(a):
    width = len(a[0])
    dp = {0: 0}
    for row in a:
        good = sum(1 << i for i, c in enumerate(row) if c == ".")
        dp = {
            x: x.bit_count()
            + max(s for y, s in dp.items() if not (x & (y >> 1 | y << 1)))
            for x in range(1 << width)
            if x & good == x and not x & (x << 1)
        }
    return max(dp.values())


def check(t, n, fn, args, expected, public):
    a, *rest = args
    if n in (843, 1095, 1237):
        return interactive(t, n, fn, args)
    if n in (863, 894, 919, 1110, 1261, 1379):
        return tree_checks(t, n, fn, args, expected)
    got = fn(*deepcopy(args))
    if n == 874:
        z = 0j
        d = 1j
        best = 0
        for c in a:
            if c < 0:
                d *= 1j if c == -2 else -1j
            else:
                for i in range(c):
                    if [int((z + d).real), int((z + d).imag)] in rest[0]:
                        break
                    z += d
                    best = max(best, int(z.real**2 + z.imag**2))
        t.assertEqual(got, best)
    elif n == 907:
        t.assertEqual(
            got,
            sum(min(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
            % 1000000007,
        )
    elif n in (924, 928):

        def cost(removed):
            live = set(rest[0]) - {removed}
            queue = list(live)
            for i in queue:
                for j, e in enumerate(a[i]):
                    if e and j not in live and (n == 924 or j != removed):
                        live.add(j)
                        queue.append(j)
            return len(live), removed

        t.assertEqual(got, min(rest[0], key=cost))
    elif n == 932:
        t.assertEqual(sorted(got), list(range(1, a + 1)))
        for i, x in enumerate(got):
            prev = set(got[:i])
            t.assertFalse(prev.intersection(2 * x - y for y in got[i + 1 :]))
    elif n == 936:
        target = rest[0]
        t.assertLessEqual(len(got), 10 * len(target))
        if not got:
            t.assertFalse(valid_stamp(a, target))
        else:
            current = ["?"] * len(target)
            for i in got:
                t.assertTrue(0 <= i <= len(target) - len(a))
                current[i : i + len(a)] = a
            t.assertEqual("".join(current), target)
    elif n == 937:
        nums = [row for row in a if row.split()[1].isdigit()]
        letters = [row for row in a if not row.split()[1].isdigit()]
        t.assertEqual(
            got, sorted(letters, key=lambda x: (x.split()[1:], x.split()[0])) + nums
        )
    elif n == 967:
        length, k = args
        want = [
            x
            for x in range(10 ** (length - 1), 10**length)
            if all(abs(int(u) - int(v)) == k for u, v in zip(str(x), str(x)[1:]))
        ]
        t.assertCountEqual(got, want)
    elif n == 969:
        t.assertLessEqual(len(got), len(a) * 10)
        for size in got:
            t.assertIn(size, range(1, len(a) + 1))
            a[:size] = reversed(a[:size])
        t.assertEqual(a, sorted(a))
    elif n == 984:
        t.assertEqual(Counter(got), Counter(a=a, b=rest[0]))
        t.assertNotIn("aaa", got)
        t.assertNotIn("bbb", got)
    elif n == 1054:
        t.assertCountEqual(got, a)
        t.assertTrue(all(x != y for x, y in zip(got, got[1:])))
    elif n == 1111:
        t.assertEqual(len(got), len(a))
        t.assertTrue(set(got) <= {0, 1})
        t.assertEqual(
            max(
                bracket_depth(t, "".join(x for i, x in zip(got, a) if i == v))
                for v in (0, 1)
            ),
            (bracket_depth(t, a) + 1) // 2,
        )
    elif n == 1125:
        people = rest[0]

        def qualified(ids):
            return {s for i in ids for s in people[i]} == set(a)

        t.assertTrue(set(got) <= set(range(len(people))))
        t.assertTrue(qualified(got))
        t.assertFalse(
            any(
                qualified(group)
                for group in combinations(range(len(people)), len(got) - 1)
            )
        )
    elif n == 1138:
        validate_path(t, a, got)
    elif n == 1156:
        xs = list(a)
        best = 1
        for i, j in combinations(range(len(a)), 2):
            xs[i], xs[j] = xs[j], xs[i]
            best = max(best, max(len(list(group)) for k, group in groupby(xs)))
            xs[i], xs[j] = xs[j], xs[i]
        t.assertEqual(got, best)
    elif n == 1203:
        if got:
            t.assertTrue(valid_order(got, *args))
        else:
            t.assertFalse(any(valid_order(p, *args) for p in permutations(range(a))))
    elif n == 1220:
        adj = dict(a="e", e="ai", i="aeou", o="iu", u="a")
        current = {c: 1 for c in adj}
        for _ in range(a - 1):
            new = Counter()
            for c, count in current.items():
                for y in adj[c]:
                    new[y] += count
            current = new
        t.assertEqual(got, sum(current.values()) % 1000000007)
    elif n == 1282:
        t.assertCountEqual(sum(got, []), range(len(a)))
        for members in got:
            t.assertTrue(members)
            t.assertTrue(all(a[i] == len(members) for i in members))
    elif n == 1288:
        t.assertEqual(
            got,
            sum(
                not any(i != j and u <= x and y <= v for j, (u, v) in enumerate(a))
                for i, (x, y) in enumerate(a)
            ),
        )
    elif n == 1296:
        width = rest[0]

        def can(vals):
            if not vals:
                return True
            if len(vals) % width:
                return False
            start = vals[0]
            return any(
                all(vals[k] == start + d for d, k in enumerate(ids, 1))
                and can([vals[k] for k in range(1, len(vals)) if k not in ids])
                for ids in combinations(range(1, len(vals)), width - 1)
            )

        t.assertIs(got, can(sorted(a)))
    elif n == 1301:
        t.assertEqual(got, all_paths(a))
    elif n == 1304:
        t.assertEqual(len(got), a)
        t.assertEqual(len(set(got)), a)
        t.assertEqual(sum(got), 0)
    elif n == 1317:
        t.assertEqual(len(got), 2)
        t.assertTrue(all(x > 0 and "0" not in str(x) for x in got))
        t.assertEqual(sum(got), a)
    elif n == 1323:
        s = str(a)
        t.assertEqual(got, max(int(s[:i] + "9" + s[i + 1 :]) for i in range(len(s))))
    elif n == 1344:
        d = abs(a * 30 + rest[0] / 2 - rest[0] * 6)
        t.assertAlmostEqual(got, min(d, 360 - d))
    elif n == 1349:
        t.assertEqual(got, exam(a))
    elif n == 1362:
        t.assertEqual(len(got), 2)
        t.assertIn(math.prod(got), [a + 1, a + 2])
        t.assertGreater(min(got), 0)
        t.assertEqual(
            abs(got[1] - got[0]),
            min(
                abs(x // d - d)
                for x in (a + 1, a + 2)
                for d in range(1, math.isqrt(x) + 1)
                if x % d == 0
            ),
        )
    elif n == 1374:
        t.assertEqual(len(got), a)
        t.assertTrue(all(x % 2 == 1 for x in Counter(got).values()))
    else:
        raise AssertionError(n)


def generate(n):
    r = random.Random(n)
    ri = r.randint
    if n == 919:
        yield from lcr_a_gen("LCR 043")
        return
    if n == 894:
        for size in range(1, 16):
            yield [size]
        return
    if n == 984:
        for a, b in product(range(21), repeat=2):
            if a + b and max(a, b) <= 2 * (min(a, b) + 1):
                yield [a, b]
        return
    if n == 1317:
        for x in range(2, 10001):
            yield [x]
        return
    if n == 1095:
        yield [list(range(5000)) + list(range(5000, 0, -1)), 1]
    if n == 1138:
        yield ["zzzazaezfz"]
    if n == 1296:
        yield [[1, 1, 2, 2, 3, 3], 3]
    for _ in range(42):
        size = ri(1, 12)
        seq = r.choices(range(1, 12), k=size)

        def word(size):
            return "".join(r.choices("abcd", k=size))

        if n == 843:
            words = sorted({word(6) for _ in range(ri(1, 40))})
            yield [r.choice(words), words, 10]
        elif n == 863:
            data = random_bst(r, size)
            yield [data, r.choice([v for v in data if v]), ri(0, 10)]
        elif n == 874:
            yield [
                r.choices([-1, -2, 1, 2, 3, 4, 5, 6, 7, 8, 9], k=45),
                [[ri(-10, 10), ri(-10, 10)] for _ in range(20)],
            ]
        elif n == 907:
            yield [seq]
        elif n in (924, 928):
            size += 1
            graph = [[1] * size for _ in range(size)]
            for i, j in combinations(range(size), 2):
                graph[i][j] = graph[j][i] = int(ri(1, 5) == 1)
            yield [graph, r.sample(range(size), ri(1, size - 1))]
        elif n == 932:
            yield [ri(1, 100)]
        elif n == 936:
            m = ri(1, min(size, 4))
            stamp = word(m)
            if ri(0, 1):
                arr = ["?"] * size
                starts = list(range(size - m + 1))
                r.shuffle(starts)
                for i in starts:
                    arr[i : i + m] = stamp
                yield [stamp, "".join(arr)]
            else:
                yield [stamp, word(size)]
        elif n == 937:
            yield [
                [
                    str(i) + " " + r.choice(["a c", "a b", "abc", "cc x", "2 1", "3 2"])
                    for i in range(size)
                ]
            ]
        elif n == 967:
            yield [ri(2, 4), ri(0, 9)]
        elif n == 969:
            yield [r.sample(range(1, size + 1), size)]
        elif n == 1054:
            seq = [i % ri(2, 6) for i in range(size)]
            if max(Counter(seq).values()) > (size + 1) // 2:
                seq = [i % 2 for i in range(size)]
            r.shuffle(seq)
            yield [seq]
        elif n == 1095:
            peak = ri(15, 50)
            data = (
                sorted(r.sample(range(peak), size))
                + [peak]
                + sorted(r.sample(range(peak), ri(1, 10)), reverse=True)
            )
            yield [data, ri(0, peak + 2)]
        elif n == 1110:
            data = random_bst(r, size)
            yield [data, r.sample([v for v in data if v], ri(1, size))]
        elif n == 1111:
            s = ""
            for _ in range(size):
                i = ri(0, len(s))
                s = s[:i] + "()" + s[i:]
            yield [s]
        elif n == 1125:
            skills = list("abcdef"[: ri(1, 6)])
            people = [r.sample(skills, ri(0, len(skills))) for _ in range(size)]
            people.extend([[x] for x in skills if not any(x in y for y in people)])
            yield [skills, people]
        elif n == 1138:
            yield ["".join(r.choices("abcdefghijklmnopqrstuvwxyz", k=35))]
        elif n == 1156:
            yield [word(size)]
        elif n == 1203:
            size = ri(2, 6)
            m = ri(1, size)
            yield [
                size,
                m,
                [ri(-1, m - 1) for _ in range(size)],
                [
                    [j for j in range(size) if i != j and ri(0, 5) == 0]
                    for i in range(size)
                ],
            ]
        elif n == 1220:
            yield [ri(1, 120)]
        elif n == 1237:
            yield [ri(1, 5), ri(1, 80)]
        elif n == 1261:
            values = [-1 if x else None for x in random_bst(r, size)]
            yield [
                ["FindElements"] + ["find"] * 16,
                [[values]] + [[ri(0, 30)] for _ in range(16)],
            ]
        elif n == 1282:
            groups = [v for v in seq for _ in range(v)]
            r.shuffle(groups)
            yield [groups]
        elif n == 1288:
            yield [list(map(list, r.sample(list(combinations(range(12), 2)), size)))]
        elif n == 1296:
            yield [seq, ri(1, min(4, size))]
        elif n == 1301:
            m = ri(2, 6)
            board = [r.choices("12345XX", k=m) for _ in range(m)]
            board[0][0] = "E"
            board[-1][-1] = "S"
            yield [list(map("".join, board))]
        elif n in (1304, 1374):
            yield [ri(1, 500)]
        elif n == 1323:
            yield [int("".join(r.choices("69", k=ri(1, 4))))]
        elif n == 1344:
            yield [ri(1, 12), ri(0, 59)]
        elif n == 1349:
            m = ri(1, 7)
            yield [[r.choices("..#", k=m) for _ in range(ri(1, 7))]]
        elif n == 1362:
            yield [ri(1, 1000000)]
        elif n == 1379:
            data = random_bst(r, size)
            yield [data, r.choice([v for v in data if v])]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        843,
        863,
        874,
        894,
        907,
        919,
        924,
        928,
        932,
        936,
        937,
        967,
        969,
        984,
        1054,
        1095,
        1110,
        1111,
        1125,
        1138,
        1156,
        1203,
        1220,
        1237,
        1261,
        1282,
        1288,
        1296,
        1301,
        1304,
        1317,
        1323,
        1344,
        1349,
        1362,
        1374,
        1379,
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
