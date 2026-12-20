"""Extra reproducible edge cases for all official CN Hot 100 answers.

Explicit expected results are independent of the selected implementations.
The default suite exercises all languages. --stress adds larger Python tests.
"""

import argparse
import collections
import itertools
import json
import math
import random
import runpy
import statistics
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import check_native as native
from check_python import hot

BASE = Path(__file__).resolve().parent
INT_MIN, INT_MAX = -(1 << 31), (1 << 31) - 1


def edge_cases():
    cases = collections.defaultdict(list)

    def put(n, args, want):
        cases[n].append(dict(args=args, want=want))

    put(1, [[10**9, -(10**9), 7], 0], [0, 1])
    put(1, [[3, 3], 6], [0, 1])
    put(
        49,
        [["", "a", "aa", "", "abc", "bac"]],
        [["", ""], ["a"], ["aa"], ["abc", "bac"]],
    )
    put(
        49,
        [["a" * 99 + "z", "z" + "a" * 99, "z" * 100]],
        [["a" * 99 + "z", "z" + "a" * 99], ["z" * 100]],
    )
    put(128, [[-(10**9), -2, -2, -1, 1, 0, 10**9]], 4)
    put(128, [[]], 0)
    put(283, [[0, INT_MIN, 0, 0, INT_MAX, -1]], [INT_MIN, INT_MAX, -1, 0, 0, 0])
    put(283, [[0]], [0])
    put(11, [[10000, 0, 0, 10000]], 30000)
    put(11, [[0, 0]], 0)
    put(
        15,
        [[-100000, 100000, -1, 0, 0, 0, 1, 1]],
        [[-100000, 0, 100000], [-1, 0, 1], [0, 0, 0]],
    )
    put(15, [[-2, 0, 0, 2, 2]], [[-2, 0, 2]])
    put(42, [[100000, 0, 2, 0, 100000]], 299998)
    put(42, [[7, 7, 7, 7]], 0)
    put(3, [""], 0)
    put(3, ["a a!A"], 4)
    put(438, ["aaaaaaaa", "aaa"], list(range(6)))
    put(438, ["a", "aa"], [])
    put(560, [[0] * 200, 0], 20100)
    put(560, [[-1, 1, -1, 1], 0], 4)
    put(239, [[2, 1, 2, 1, 1, 3], 3], [2, 2, 2, 3])
    put(239, [[-10000, 10000], 1], [-10000, 10000])
    put(76, ["z" * 120 + "aBbA", "ABa"], "aBbA")
    put(76, ["abc", "aa"], "")
    put(53, [[-10000, -1, -3]], -1)
    put(53, [[10000] * 256], 2560000)
    put(
        56, [[[0, 0], [0, 1], [3, 4], [1, 3], [10000, 10000]]], [[0, 4], [10000, 10000]]
    )
    put(56, [[[3, 3], [3, 3]]], [[3, 3]])
    put(189, [[1, 2, 3, 4, 5, 6], 100000], [3, 4, 5, 6, 1, 2])
    put(189, [[INT_MIN, INT_MAX], 0], [INT_MIN, INT_MAX])
    put(238, [[0, -1, 1, 0]], [0, 0, 0, 0])
    put(238, [[-1, 1, 0, 3, -3]], [0, 0, 9, 0, 0])
    put(41, [[INT_MIN, 2, 2, INT_MAX, 1]], 3)
    put(41, [[3, 2, 1]], 4)
    put(73, [[[INT_MIN, 0, 7]]], [[0, 0, 0]])
    put(73, [[[1, 1, 1], [0, 1, 1], [1, 1, 1]]], [[0, 1, 1], [0, 0, 0], [0, 1, 1]])
    put(54, [[[1], [2], [3], [4]]], [1, 2, 3, 4])
    put(
        54,
        [[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]],
        [1, 2, 3, 6, 9, 12, 11, 10, 7, 4, 5, 8],
    )
    put(48, [[[5]]], [[5]])
    put(48, [[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], [[7, 4, 1], [8, 5, 2], [9, 6, 3]])
    for x in (-1, 5, 13):
        put(240, [[[i + j for j in range(10)] for i in range(4)], x], 0 <= x <= 12)
    put(160, [5, [5, 5], [5, 5, 5], 1, 2], True)
    put(160, [0, [1, 1], [1, 1], 2, 2], True)
    put(206, [[]], [])
    put(206, [[3, 3, 4, 3]], [3, 4, 3, 3])
    put(234, [[0, 0, 1, 0, 0]], True)
    put(234, [[0, 0, 1, 1]], False)
    for data, pos in (([5], 0), ([2, 2, 2, 2], 2), ([1, 1], -1), ([], -1)):
        put(141, [data, pos], pos >= 0)
        put(142, [data, pos], pos)
    put(21, [[0, 0, 1], [-1, 0, 1]], [-1, 0, 0, 0, 1, 1])
    put(21, [[], []], [])
    put(2, [[9] * 100, [1]], [0] * 100 + [1])
    put(2, [[0], [0]], [0])
    put(19, [[1], 1], [])
    put(19, [[1, 2, 3], 3], [2, 3])
    put(24, [[1, 2, 3, 4, 5]], [2, 1, 4, 3, 5])
    put(24, [[]], [])
    put(25, [[1, 2, 3, 4, 5, 6, 7], 3], [3, 2, 1, 6, 5, 4, 7])
    put(25, [[4], 1], [4])
    put(138, [[[3, 2], [3, 1], [3, 0], [3, None]]], True)
    put(138, [[]], True)
    put(148, [[5, -100000, 5, 0, 100000, -1]], [-100000, -1, 0, 5, 5, 100000])
    put(148, [[]], [])
    put(23, [[[], [1, 1], [], [1, 1, 3], [1, 2]]], [1, 1, 1, 1, 1, 2, 3])
    put(23, [[]], [])
    put(
        146,
        [
            ["LRUCache", "put", "put", "get", "put", "get", "get"],
            [[1], [3, 4], [3, 7], [3], [4, 0], [3], [4]],
        ],
        [None, None, 7, None, -1, 0],
    )
    put(
        146,
        [
            ["LRUCache", "put", "put", "put", "put", "get", "get"],
            [[2], [0, 0], [1, 1], [0, 42], [2, 2], [0], [1]],
        ],
        [None, None, None, None, 42, -1],
    )
    for n, empty, one in [
        (94, [], [9]),
        (104, 0, 1),
        (226, [], [9]),
        (102, [], [[9]]),
        (199, [], [9]),
        (114, [], [9]),
    ]:
        put(n, [[]], empty)
        put(n, [[9]], one)
    put(94, [[2, 1, None, None, 3]], [1, 3, 2])
    put(226, [[1, None, 2, 3]], [1, 2, None, None, 3])
    put(101, [[1, 2, 2, None, 3, None, 3]], False)
    put(101, [[1, 2, 2, None, 3, 3, None]], True)
    put(543, [[4]], 0)
    put(543, [[1, 2, None, 3, 4, 5, None, None, 6]], 4)
    put(102, [[1, None, 2, 3, 4]], [[1], [2], [3, 4]])
    put(108, [[1, 2]], [2, 1])
    put(108, [[-10000, 0, 1, 10000]], [1, 0, 10000, -10000])
    put(98, [[0, INT_MIN, INT_MAX]], True)
    put(98, [[5, 3, 7, None, 6]], False)
    put(98, [[0, 0]], False)
    put(230, [[3, 1, 5, None, 2, 4, 6], 1], 1)
    put(230, [[3, 1, 5, None, 2, 4, 6], 6], 6)
    put(199, [[1, 2, 3, None, 4, None, None, 5]], [1, 3, 4, 5])
    put(
        114,
        [[1, 2, 3, 4, 5, None, 6]],
        [1, None, 2, None, 4, None, 5, None, 3, None, 6],
    )
    put(105, [[2, 1, 0], [0, 1, 2]], [2, 1, None, 0])
    put(105, [[-3000, 3000], [-3000, 3000]], [-3000, None, 3000])
    put(437, [[0, 0, 0, 0], 0], 8)
    put(437, [[10**9, None, 10**9, None, 10**9, None, 10**9, None, 294967296], 0], 0)
    put(236, [[1, 2, 3, 4, 5], 2, 4], 2)
    put(236, [[1, 2, 3, 4, 5], 5, 3], 1)
    put(124, [[-3, -2, -5]], -2)
    put(124, [[-100, 2, -50, 4, 5]], 11)
    put(200, [[list("101"), list("010"), list("101")]], 5)
    put(200, [[list("000")]], 0)
    put(994, [[[2, 1, 2]]], 1)
    put(994, [[[1, 0, 2]]], -1)
    put(994, [[[0]]], 0)
    put(207, [4, [[1, 0], [2, 3], [3, 2]]], False)
    put(207, [5, [[3, 4], [2, 4], [1, 3], [1, 2]]], True)
    put(
        208,
        [
            ["Trie", "insert", "search", "startsWith", "insert", "insert", "search"],
            [[], ["aba"], ["ab"], ["ab"], ["ab"], ["ab"], ["ab"]],
        ],
        [None, False, True, None, None, True],
    )
    put(
        208,
        [
            ["Trie", "search", "startsWith", "insert", "search"],
            [[], ["a"], ["z"], ["z" * 100], ["z" * 100]],
        ],
        [False, False, None, True],
    )
    put(46, [[-1, 0, 1]], [list(x) for x in itertools.permutations([-1, 0, 1])])
    put(46, [[0]], [[0]])
    put(78, [[-10, 10]], [[], [-10], [10], [-10, 10]])
    put(78, [[0]], [[], [0]])
    put(17, ["79"], ["".join(x) for x in itertools.product("pqrs", "wxyz")])
    put(17, ["2"], ["a", "b", "c"])
    put(39, [[7, 2, 3], 7], [[2, 2, 3], [7]])
    put(39, [[2], 1], [])
    put(22, [1], ["()"])
    put(22, [3], ["((()))", "(()())", "(())()", "()(())", "()()()"])
    put(79, [[list("AB"), list("BA")], "ABABA"], False)
    put(
        79,
        [[list("aaaaaa") for _ in range(5)] + [list("aaaaaz")], "zaaaaaaaaaaaaaa"],
        True,
    )
    put(79, [[list("aab"), list("baa")], "bb"], False)
    put(131, ["aba"], [["a", "b", "a"], ["aba"]])
    put(131, ["aaa"], [["a", "a", "a"], ["a", "aa"], ["aa", "a"], ["aaa"]])
    put(51, [1], [["Q"]])
    put(51, [3], [])
    put(51, [4], [[".Q..", "...Q", "Q...", "..Q."], ["..Q.", "Q...", "...Q", ".Q.."]])
    put(35, [[1], 0], 0)
    put(35, [[1], 2], 1)
    put(74, [[[1, 2], [4, 8]], 3], False)
    put(74, [[[1], [4], [7]], 4], True)
    put(34, [[], 1], [-1, -1])
    put(34, [[5] * 200, 5], [0, 199])
    put(33, [[3, 4, 5, 1, 2], 0], -1)
    put(33, [[2, 1], 1], 1)
    put(153, [[1]], 1)
    put(153, [[2, 3, 4, 5, 1]], 1)
    put(4, [[], [-1000000, 1000000]], 0.0)
    put(4, [[1, 1, 1], [1, 1]], 1.0)
    put(20, ["([)]"], False)
    put(20, ["(" * 128 + ")" * 128], True)
    put(
        155,
        [
            [
                "MinStack",
                "push",
                "push",
                "push",
                "getMin",
                "pop",
                "pop",
                "top",
                "getMin",
            ],
            [[], [INT_MAX], [INT_MIN], [INT_MIN], [], [], [], [], []],
        ],
        [None, None, None, INT_MIN, None, None, INT_MAX, INT_MAX],
    )
    put(
        155,
        [
            ["MinStack", "push", "pop", "push", "getMin"],
            [[], [INT_MIN], [], [INT_MAX], []],
        ],
        [None, None, None, INT_MAX],
    )
    put(394, ["xyz10[a2[b]]z"], "xyz" + "abb" * 10 + "z")
    put(394, ["1[1[a]b]c"], "abc")
    put(739, [[100, 30, 30, 99, 99, 100]], [0, 2, 1, 2, 1, 0])
    put(739, [list(range(100, 29, -1))], [0] * 71)
    put(84, [[10000] * 100], 1000000)
    put(84, [list(range(1, 101))], 2550)
    put(215, [[-10000, 2, 10000, 2, -10000], 3], 2)
    put(215, [[0] * 64, 64], 0)
    put(347, [[-10000, 10000, 1, 10000, -10000, 10000], 2], [10000, -10000])
    put(347, [[2, 2, 2], 1], [2])
    put(
        295,
        [
            [
                "MedianFinder",
                "addNum",
                "addNum",
                "findMedian",
                "addNum",
                "findMedian",
                "addNum",
                "findMedian",
            ],
            [[], [-100000], [100000], [], [1], [], [0], []],
        ],
        [None, None, 0.0, None, 1.0, None, 0.5],
    )
    put(
        295,
        [
            ["MedianFinder", "addNum", "addNum", "addNum", "addNum", "findMedian"],
            [[], [0], [0], [0], [0], []],
        ],
        [None, None, None, None, 0.0],
    )
    put(121, [[8, 7, 6, 5, 4, 3, 2, 1]], 0)
    put(121, [[10, 1, 3, 0, 9]], 9)
    put(55, [[0]], True)
    put(55, [[1, 0, 3, 4]], False)
    put(45, [[0]], 0)
    put(45, [[1] * 128], 127)
    put(763, ["abaccbdeef"], [6, 1, 2, 1])
    put(763, ["z" * 100], [100])
    put(70, [1], 1)
    put(70, [45], 1836311903)
    put(118, [1], [[1]])
    put(118, [30], [[math.comb(n, k) for k in range(n + 1)] for n in range(30)])
    put(198, [[0] * 100], 0)
    put(198, [[400] * 100], 20000)
    for n, answer in [(1, 1), (7, 4), (48, 3), (65, 2), (9999, 4), (10000, 1)]:
        put(279, [n], answer)
    put(322, [[INT_MAX, 2], 3], -1)
    put(322, [[1, 7, 10], 14], 2)
    put(322, [[INT_MAX], 0], 0)
    put(139, ["a" * 299 + "b", ["a", "aa", "aaaa", "aaaaa"]], False)
    put(139, ["aaaaaaa", ["aaa", "aaaa"]], True)
    put(300, [[9] * 100], 1)
    put(300, [[1, 2, 2, 3, -10000, 4, 10000]], 5)
    put(152, [[-2]], -2)
    put(152, [[-2, -3, 0, -2, -3, -4]], 12)
    put(416, [[100] * 200], True)
    put(416, [[100, 1, 1, 2, 2]], False)
    put(416, [[64, 64, 64, 64]], True)
    put(32, [")(" * 50], 98)
    put(32, [""], 0)
    put(62, [1, 100], 1)
    put(62, [17, 17], math.comb(32, 16))
    put(64, [[[7], [0], [9], [1]]], 17)
    put(64, [[[9] * 16 for _ in range(16)]], 279)
    put(5, ["a" * 250], "a" * 250)
    put(5, ["xyz99zyxv"], "xyz99zyx")
    for n in (63, 64, 65, 127, 128, 129, 511, 1000):
        put(1143, [("ab" * n)[:n], ("ba" * n)[:n]], n - 1)
    put(1143, ["a" * 124 + "bcde", "xy" + "a" * 124 + "d"], 125)
    put(72, ["", "a" * 500], 500)
    put(72, ["a" * 500, "b" * 500], 500)
    put(72, ["ca" + "z" * 200 + "b", "ca" + "z" * 199 + "xb"], 1)
    put(136, [[-30000, 1, 1, 0, 0]], -30000)
    put(136, [[30000]], 30000)
    put(169, [[1, 1, 1, -1, -1, -1, -1]], -1)
    put(169, [[3]], 3)
    put(75, [[0, 0, 2, 2, 1, 1]], [0, 0, 1, 1, 2, 2])
    put(75, [[2]], [2])
    put(31, [[1, 5, 1]], [5, 1, 1])
    put(31, [[3, 2, 1]], [1, 2, 3])
    put(287, [[2, 2, 2, 2, 2]], 2)
    put(287, [[1, 1]], 1)
    # Exercise every count field, including the carry boundaries of compact keys.
    for repeats in (63, 64, 99):
        groups = []
        for i in range(26):
            x, y = chr(97 + i), chr(97 + (i + 1) % 26)
            groups.append([x * repeats + y, y + x * repeats])
        put(49, [[w for g in groups for w in g]], groups)

    # The complete official range, using all balanced bit sequences as the oracle.
    for pairs in range(1, 9):
        good = []
        for left in itertools.combinations(range(2 * pairs), pairs):
            if all(index <= 2 * i for i, index in enumerate(left)):
                good.append(
                    "".join("(" if i in left else ")" for i in range(2 * pairs))
                )
        assert len(good) == math.comb(2 * pairs, pairs) // (pairs + 1)
        put(22, [pairs], good)

    # Enumerating multiplicities gives the unique expected set, in any order.
    for coins in ((7, 9, 12, 15), (2, 17, 40), (39, 16, 6, 8)):
        ways = collections.defaultdict(list)
        for times in itertools.product(*(range(40 // v + 1) for v in coins)):
            total = sum(t * v for t, v in zip(times, coins))
            if 0 < total <= 40:
                ways[total].append([v for t, v in zip(times, coins) for _ in range(t)])
        for total in range(1, 41):
            put(39, [list(coins), total], ways[total])
    assert len(cases) == 100
    assert sum(map(len, cases.values())) == 359
    examples = load("examples.json")
    assert set(map(int, examples)) == set(cases)
    for key, example in examples.items():
        put(int(key), example["args"], example["want"])
    return cases


def bind(path, info, n):
    env = dict(TreeNode=hot.TreeNode, ListNode=hot.ListNode, Node=hot.ListNode)
    cls = runpy.run_path(str(path), init_globals=env)[info["class"]]
    return cls if n in hot.SPECIAL else getattr(cls(), info["method"])


def exercise(n, fn, row):
    args = deepcopy(row["args"])
    t = unittest.TestCase()
    if n in hot.SPECIAL:
        hot.check_design(t, n, fn, args)
    elif n in hot.LINKED:
        hot.check_list(t, n, fn, args)
    elif n in hot.TREES:
        hot.check_tree(t, n, fn, args)
    else:
        want = row["want"]
        if n == 287:
            original = args[0].copy()
        if n == 79:
            original = deepcopy(args[0])
        got = fn(*args)
        if n in (283, 189, 73, 48, 75, 31):
            t.assertIsNone(got)
            got = args[0]
        if n in (79, 287):
            t.assertEqual(args[0], original)
        if not native.valid(n, row["args"], got, want):
            raise AssertionError(
                (n, repr(row["args"])[:130], str(got)[:100], str(want)[:100])
            )


def load(name):
    return json.loads((BASE / name).read_text())


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+")
    p.add_argument(
        "--lang", choices=["python3", "java", "cpp", "both", "all"], default="all"
    )
    p.add_argument(
        "--stress",
        action="store_true",
        help="also check large inputs and exhaustive Python oracles",
    )
    options = p.parse_args()
    cases = edge_cases()
    data = load("native_cases.json")
    pydata = load("python_cases.json")
    items = load("index.json")["questions"]
    assert (
        set(cases)
        == {q["number"] for q in items}
        == set(map(int, data))
        == set(map(int, pydata))
    )
    assert not options.only or set(options.only) <= set(cases)
    counts = collections.Counter()
    impls = collections.Counter()
    jobs = collections.defaultdict(dict)
    for q in items:
        n = q["number"]
        if options.only and n not in options.only:
            continue
        data[str(n)]["cases"] = cases[n]
        for e in q["entries"]:
            lang = e["language"]
            if options.lang not in (lang, "all") and not (
                options.lang == "both" and lang in ("java", "cpp")
            ):
                continue
            src = BASE / str(n) / e["file"]
            assert (
                src.parent == BASE / str(n)
                and not src.is_symlink()
                and native.digest(src) == e["source_sha256"]
            )
            impls[lang] += 1
            if lang == "python3":
                try:
                    fn = bind(src, pydata[str(n)], n)
                    for row in cases[n]:
                        exercise(n, fn, row)
                    counts[lang] += len(cases[n])
                    if options.stress:
                        counts["extra_python3"] += stress(n, fn)
                except Exception as exc:
                    raise RuntimeError(f"{n} {src.name}") from exc
            else:
                jobs[lang, e["file"]][n] = src
    for (lang, filename), sources in jobs.items():
        numbers = sorted(sources)
        for i in range(0, len(numbers), 18):
            group = numbers[i : i + 18]
            with tempfile.TemporaryDirectory(prefix="hot100_edges_") as work:
                native.compile_group(group, data, lang, work, sources)
            counts[lang] += sum(len(cases[n]) for n in group)
    assert counts
    print(json.dumps(dict(implementations=impls, checks=counts), sort_keys=True))


def stress(n, fn):
    """Use independent invariants and oracles for large or exhaustive cases."""
    t = unittest.TestCase()
    rng = random.Random(50000 + n)
    count = 0

    def expect(args, want):
        nonlocal count
        exercise(n, fn, dict(args=args, want=want))
        count += 1

    def checked(ok):
        nonlocal count
        t.assertTrue(ok)
        count += 1

    def compare(args):
        nonlocal count
        hot.check_values(t, n, fn, args)
        count += 1

    if n == 1:
        expect([list(range(9999)) + [-(10**9)], -(10**9) + 9998], [9998, 9999])
    elif n == 49:
        words = ["acb", "bac", "abc", "x", "zz"] * 2000
        expect([words], [["acb", "bac", "abc"] * 2000, ["x"] * 2000, ["zz"] * 2000])
    elif n == 128:
        a = list(range(-50000, 50000))
        rng.shuffle(a)
        expect([a], 100000)
        expect([[9] * 100000], 1)
    elif n == 283:
        a = [-1, 0, INT_MIN, 0, INT_MAX] * 2000
        expect([a], [-1, INT_MIN, INT_MAX] * 2000 + [0] * 4000)
    elif n == 11:
        expect([[10000] + [0] * 99998 + [10000]], 999990000)
        for a in itertools.product(range(4), repeat=5):
            compare([list(a)])
    elif n == 15:
        expect([[0] * 3000], [[0, 0, 0]])
        for a in itertools.combinations_with_replacement(range(-3, 4), 6):
            compare([list(a)])
    elif n == 42:
        expect([[100000] + [0] * 19998 + [100000]], 1999800000)
        for a in itertools.product(range(3), repeat=7):
            compare([list(a)])
    elif n == 3:
        expect(["a1B? " * 10000], 5)
    elif n == 438:
        expect(["ab" * 15000, "ba"], list(range(29999)))
    elif n == 560:
        expect([[0] * 20000, 0], 200010000)
        for a in itertools.product((-1, 0, 1), repeat=6):
            for k in (-1, 0, 1):
                compare([list(a), k])
    elif n == 239:
        a = ([0] * 499 + [1]) * 200
        expect([a, 500], [1] * (len(a) - 499))
        for a in itertools.product((-1, 0, 1), repeat=5):
            for k in range(1, 6):
                compare([list(a), k])
    elif n == 76:
        expect(["a" * 99995 + "ACzCB", "BCCA"], "ACzCB")
    elif n == 53:
        expect([[-1] * 100000], -1)
        expect([[10000] * 100000], 10**9)
    elif n == 56:
        expect([[[i, i + 1] for i in range(10000)]], [[0, 10000]])
    elif n == 189:
        a = list(range(100000))
        for k in [0, 1, 40000, 99999, 100000]:
            expect([a, k], a[-k:] + a[:-k])
    elif n == 238:
        expect([[1] * 99999 + [0]], [0] * 99999 + [1])
        for a in itertools.product((-1, 0, 1), repeat=6):
            compare([list(a)])
    elif n == 41:
        expect([list(range(100000, 0, -1))], 100001)
        for a in itertools.product((-1, 0, 1, 2, 3, 4), repeat=5):
            expect([list(a)], next(x for x in range(1, 7) if x not in a))
    elif n == 73:
        grid = [[1] * 200 for _ in range(200)]
        for i in range(200):
            grid[i][i] = 0
        expect([grid], [[0] * 200 for _ in range(200)])
    elif n == 54:
        compare([[[i * 5 + j for j in range(10)] for i in range(10)]])
    elif n == 48:
        for size in range(1, 21):
            compare([[[i * size + j for j in range(size)] for i in range(size)]])
    elif n == 240:
        grid = [[2 * (i + j) for j in range(300)] for i in range(300)]
        for x in (-1, 0, 301, 398, 1196, 1198):
            expect([grid, x], 0 <= x <= 1196 and x % 2 == 0)
    elif n in hot.LINKED:
        raw = {
            2: [[9] * 100, [9] * 100],
            19: [list(range(20)), 20],
            21: [list(range(50)), list(range(50))],
            23: [[[i % 99] for i in range(10000)]],
            24: [list(range(100))],
            25: [[i % 100 for i in range(5000)], 333],
            138: [[[i % 7, 999 - i] for i in range(1000)]],
            141: [[3] * 10000, 9999],
            142: [[3] * 10000, 9998],
            148: [[rng.randrange(-1000, 1001) for _ in range(50000)]],
            160: [8, [1] * 15000 + [8], [1] * 20000 + [8], 15000, 20000],
            206: [list(range(5000))],
            234: [[0, 1, 1, 0] * 25000],
        }[n]
        hot.check_list(t, n, fn, raw)
        count += 1
    elif n in hot.TREES:
        size = {
            94: 100,
            98: 10000,
            101: 1000,
            102: 2000,
            104: 10000,
            105: 3000,
            108: 10000,
            114: 2000,
            124: 30000,
            199: 100,
            226: 100,
            230: 10000,
            236: 100000,
            437: 1000,
            543: 10000,
        }[n]
        if n == 108:
            hot.check_tree(t, 108, fn, [list(range(size))])
            return 1
        chain = [
            hot.TreeNode(
                0
                if n == 437
                else 1 if n == 124 else i if n in (98, 105, 230, 236) else i % 91
            )
            for i in range(size)
        ]
        for a, b in zip(chain, chain[1:]):
            a.right = b
        root = chain[0]
        if n == 94:
            checked(fn(root) == [p.val for p in chain])
        elif n == 98:
            checked(fn(root))
        elif n == 101:
            checked(not fn(root))
        elif n == 102:
            checked(fn(root) == [[p.val] for p in chain])
        elif n == 104:
            checked(fn(root) == size)
        elif n == 105:
            p = fn(list(range(size)), list(range(size)))
            for i in range(size):
                t.assertEqual((p.val, p.left), (i, None))
                p = p.right
            checked(p is None)
        elif n == 114:
            for a, b in zip(chain, chain[1:]):
                a.left = b
                a.right = None
            t.assertIsNone(fn(root))
            checked(
                all(
                    p.left is None and p.right is following
                    for p, following in zip(chain, chain[1:] + [None])
                )
            )
        elif n == 124:
            checked(fn(root) == size)
        elif n == 199:
            checked(fn(root) == [p.val for p in chain])
        elif n == 226:
            checked(
                fn(root) is root
                and all(
                    p.right is None and p.left is step
                    for p, step in zip(chain, chain[1:] + [None])
                )
            )
        elif n == 230:
            checked(fn(root, size) == size - 1)
            checked(fn(root, 1) == 0)
        elif n == 236:
            checked(fn(root, chain[size // 2], chain[-1]) is chain[size // 2])
        elif n == 437:
            checked(fn(root, 0) == size * (size + 1) // 2)
            for alternating in (False, True):
                node = root
                for i in range(size):
                    node.val = -(10**9) if alternating and i % 2 else 10**9
                    node = node.right
                checked(fn(root, 0) == (250000 if alternating else 0))
        elif n == 543:
            checked(fn(root) == size - 1)
        if n not in (114, 226):
            t.assertTrue(
                all(
                    p.left is None and p.right is step
                    for p, step in zip(chain, chain[1:] + [None])
                )
            )
    elif n == 200:
        expect([[["1"] * 300 for _ in range(300)]], 1)
        expect([[[str((i + j) % 2) for j in range(300)] for i in range(300)]], 45000)
    elif n == 994:
        for cells in itertools.product(range(3), repeat=6):
            compare([[list(cells[:3]), list(cells[3:])]])
    elif n == 207:
        chain = [[i + 1, i] for i in range(1999)]
        expect([2000, chain], True)
        expect([2000, chain + [[0, 1999]]], False)
    elif n == 208:
        obj = fn()
        a = "a" * 2000
        obj.insert(a)
        checked(obj.search(a) and obj.startsWith(a[:-1]) and not obj.search(a[:-1]))
    elif n == 146:
        cache = fn(31)
        order = collections.OrderedDict()
        checks = 0
        for i in range(20000):
            key = rng.randrange(100)
            if i % 3:
                cache.put(key, i)
                order[key] = i
                order.move_to_end(key)
                if len(order) > 31:
                    order.popitem(last=False)
            else:
                t.assertEqual(cache.get(key), order.get(key, -1))
                checks += 1
                if key in order:
                    order.move_to_end(key)
        checked(checks > 6000)
    elif n == 46:
        compare([list(range(6))])
    elif n == 78:
        compare([list(range(10))])
    elif n == 17:
        compare(["7979"])
    elif n == 39:
        for coins in itertools.combinations([2, 3, 4, 5, 7, 8], 3):
            compare([list(coins), 15])
    elif n == 22:
        res = fn(8)
        checked(
            len(res) == 1430
            and len(set(res)) == 1430
            and all(len(row) == 16 and hot.valid(row) for row in res)
        )
    elif n == 79:
        for cells in itertools.product("ab", repeat=6):
            for s in ("ababab", "aaaa", "aabb", "aaabb", "bbba"):
                compare([[list(cells[:3]), list(cells[3:])], s])
    elif n == 131:
        parts = fn("a" * 16)
        checked(
            len(parts) == 32768
            and len(set(map(tuple, parts))) == 32768
            and all("".join(x) == "a" * 16 and all(x) for x in parts)
        )
    elif n == 51:
        compare([9])
    elif n in (35, 34):
        data = list(range(0, 10000, 2)) if n == 35 else [3] * 100000
        for x in [-1, 0, 3, 9998, 9999, 10000]:
            compare([data, x])
    elif n == 74:
        a = [[100 * i + j for j in range(100)] for i in range(100)]
        for x in (0, 99, 100, 9999, 10000, -1):
            compare([a, x])
    elif n in (33, 153):
        for size in range(1, 20):
            values = list(range(size))
            for step in range(size):
                a = values[step:] + values[:step]
                if n == 153:
                    expect([a], 0)
                else:
                    for x in range(-1, size + 1):
                        expect([a, x], a.index(x) if x in a else -1)
    elif n == 4:
        for _ in range(400):
            a = sorted(rng.randrange(-15, 16) for _ in range(rng.randrange(50)))
            b = sorted(rng.randrange(-15, 16) for _ in range(rng.randrange(1, 40)))
            expect([a, b], float(statistics.median(a + b)))
    elif n == 20:
        expect(["(" * 5000 + ")" * 5000], True)
        expect(["[" * 5000 + "]" * 4999 + ")"], False)
    elif n == 155:
        stack = fn()
        for v in range(0, -10000, -1):
            stack.push(v)
        for v in range(-9999, 1):
            t.assertEqual(stack.getMin(), v)
            t.assertEqual(stack.top(), v)
            stack.pop()
        count += 1
    elif n == 394:
        expect(["100[100[10[a]]]"], "a" * 100000)
    elif n == 739:
        expect([[100] * 100000], [0] * 100000)
        for temp in itertools.product(range(30, 33), repeat=6):
            a = list(temp)
            expect(
                [a],
                [
                    next((j - i for j in range(i + 1, len(a)) if a[j] > x), 0)
                    for i, x in enumerate(a)
                ],
            )
    elif n == 84:
        expect([[10000] * 100000], 10**9)
        for a in itertools.product(range(3), repeat=6):
            compare([list(a)])
    elif n == 215:
        data = [rng.randrange(-10000, 10001) for _ in range(100000)]
        expect([data, 50000], sorted(data)[50000])
        expect([[1] * 100000, 99999], 1)
    elif n == 347:
        expect([[0] * 50000 + [10000] * 30000 + [-10000] * 20000, 2], [0, 10000])
    elif n == 295:
        med = fn()
        values = []
        for i in range(10000):
            v = rng.choice([-100000, 100000, 0, rng.randrange(-100000, 100001)])
            med.addNum(v)
            values.append(v)
            if i < 80 or i % 400 == 0:
                checked(med.findMedian() == statistics.median(values))
    elif n == 121:
        expect([[10000] * 50000 + [0] * 49999 + [10000]], 10000)
    elif n == 55:
        for a in itertools.product(range(3), repeat=7):
            reached = {0}
            for i, h in enumerate(a):
                if i in reached:
                    reached.update(range(i + 1, i + h + 1))
            expect([list(a)], len(a) - 1 in reached)
    elif n == 45:
        for a in itertools.product(range(3), repeat=7):
            dist = [0] + [9] * 6
            for i, x in enumerate(a):
                for j in range(i + 1, min(7, i + x + 1)):
                    dist[j] = min(dist[j], dist[i] + 1)
            if dist[-1] < 9:
                expect([list(a)], dist[-1])
    elif n == 763:
        expect(["a" + "z" * 498 + "a"], [500])
    elif n == 70:
        for i in range(1, 46):
            expect([i], sum(math.comb(i - j, j) for j in range(i // 2 + 1)))
    elif n == 118:
        for i in range(1, 31):
            expect([i], [[math.comb(r, j) for j in range(r + 1)] for r in range(i)])
    elif n == 198:
        for a in itertools.product(range(3), repeat=6):
            compare([list(a)])
    elif n == 279:
        dp = [0]
        for i in range(1, 10001):
            dp.append(1 + min(dp[i - k * k] for k in range(1, math.isqrt(i) + 1)))
            expect([i], dp[i])
    elif n == 322:
        # 1429 sevens overshoot by 3. Reducing a seven by 2, 5 or 6 cannot remove exactly 3.
        expect([[INT_MAX, 1, 2, 5, 7], 10000], 1428 + 2)
        expect([[2, 4, 8, 64, 128], 9999], -1)
        for c in itertools.combinations(range(1, 8), 3):
            for a in range(30):
                compare([list(c), a])
    elif n == 139:
        words = ["a" * k for k in range(1, 21)]
        expect(["a" * 300, words], True)
        expect(["a" * 299 + "b", words], False)
    elif n == 300:
        expect([list(range(-1250, 1250))], 2500)
        for a in itertools.product(range(3), repeat=6):
            compare([list(a)])
    elif n == 152:
        for a in itertools.product(range(-2, 3), repeat=5):
            compare([list(a)])
    elif n == 416:
        for a in itertools.combinations_with_replacement(range(1, 7), 7):
            compare([list(a)])
        expect([[100] * 199], False)
    elif n == 32:
        expect(["()" * 15000], 30000)
        for size in range(1, 10):
            for chars in itertools.product("()", repeat=size):
                compare(["".join(chars)])
    elif n == 62:
        for m, n2 in itertools.product(range(1, 18), repeat=2):
            expect([m, n2], math.comb(m + n2 - 2, n2 - 1))
    elif n == 64:
        expect([[[200] * 200 for _ in range(200)]], 200 * 399)
    elif n == 5:
        for a in itertools.product("ab", repeat=9):
            compare(["".join(a)])
        expect(["a" * 1000], "a" * 1000)
    elif n in (72, 1143):

        def oracle(a, b):
            prev = [0] * (len(b) + 1) if n == 1143 else list(range(len(b) + 1))
            for i, c in enumerate(a, 1):
                row = [0 if n == 1143 else i]
                for j, d in enumerate(b, 1):
                    if n == 1143:
                        row.append(prev[j - 1] + 1 if c == d else max(prev[j], row[-1]))
                    else:
                        row.append(
                            min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (c != d))
                        )
                prev = row
            return prev[-1]

        for size in (1, 2, 7, 30, 31, 32, 63, 64, 65, 127, 128, 129, 250, 499, 500):
            a = "".join(rng.choices("abcd", k=size))
            b = "".join(rng.choices("abcd", k=min(500, size + 3)))
            answer = oracle(a, b)
            expect([a, b], answer)
            expect([b, a], answer)
    elif n == 136:
        expect([list(range(-7000, 7000)) * 2 + [-30000]], -30000)
    elif n == 169:
        data = list(range(24999)) + [-1] * 25001
        rng.shuffle(data)
        expect([data], -1)
    elif n == 75:
        for a in itertools.product(range(3), repeat=7):
            expect([list(a)], sorted(a))
    elif n == 31:
        for base in itertools.combinations_with_replacement(range(3), 6):
            seq = sorted(set(itertools.permutations(base)))
            for idx, a in enumerate(seq):
                expect([list(a)], list(seq[(idx + 1) % len(seq)]))
    elif n == 287:
        expect([list(range(1, 100001)) + [99999]], 99999)
        expect([[99999] + list(range(2, 100001)) + [99999]], 99999)
        expect([[100000] * 100001], 100000)
        expect([[1, 2, 2, 2, 4]], 2)
        for k in range(1, 8):
            for value in range(1, k + 1):
                for _ in range(10):
                    a = list(range(1, k + 1)) + [value]
                    rng.shuffle(a)
                    expect([a], value)
    assert count > 0, n
    return count


if __name__ == "__main__":
    run()
