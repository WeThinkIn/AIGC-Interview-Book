"""Direct oracles for design questions, graph searches, greedy and dynamic programming."""

import sys, random, unittest, heapq, math, re
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

from local_batch import Batch
from test_hot100 import linked, ListNode, collect, TreeNode, tree, nodes
from test_lcr_a import random_bst

BATCH = Batch("fourth", dict(TreeNode=TreeNode, ListNode=ListNode))


def subsets(seq):
    for k in range(len(seq) + 1):
        yield from combinations(seq, k)


def valid(s):
    bal = 0
    for c in s:
        bal += int(c == "(") - int(c == ")")
        if bal < 0:
            return False
    return bal == 0


def plus_nums(s, nums):
    if not s:
        return len(nums) >= 3
    for i in range(1, len(s) + 1):
        if i > 1 and s[0] == "0":
            break
        x = int(s[:i])
        if len(nums) >= 2 and x != nums[-1] + nums[-2]:
            continue
        if plus_nums(s[i:], nums + [x]):
            return True
    return False


def design(t, n, fn, args):
    ops, pars = args
    obj = fn(*deepcopy(pars[0]))
    got = [None]
    want = [None]
    if n in (303, 307):
        arr = pars[0][0][:]
    feed = []
    friends = defaultdict(set)
    for op, v in zip(ops[1:], pars[1:], strict=True):
        got.append(getattr(obj, op)(*v))
        val = None
        if op == "update":
            arr[v[0]] = v[1]
        elif op == "sumRange":
            val = sum(arr[v[0] : v[1] + 1])
        elif op == "postTweet":
            feed.append(v)
        elif op == "follow":
            friends[v[0]].add(v[1])
        elif op == "unfollow":
            friends[v[0]].discard(v[1])
        elif op == "getNewsFeed":
            val = [
                tid
                for uid, tid in reversed(feed)
                if uid == v[0] or uid in friends[v[0]]
            ][:10]
        else:
            raise AssertionError(op)
        want.append(val)
    t.assertEqual(got, want)
    return got


def patch_min(arr, n):
    mask = (1 << (n + 1)) - 1
    bits = 1
    for x in arr:
        bits |= bits << x
    seen = {bits & mask}
    for i in range(n + 1):
        if mask in seen:
            return i
        seen = {(b | b << x) & mask for x in range(1, n + 1) for b in seen}
    raise AssertionError(n)


def crossing(arr):
    points = {(0, 0)}
    x = y = 0
    for j, d in enumerate(arr):
        dx, dy = ((0, 1), (-1, 0), (0, -1), (1, 0))[j % 4]
        for _ in range(d):
            x += dx
            y += dy
            if (x, y) in points:
                return True
            points.add((x, y))
    return False


def rectangle(arr):
    cells = Counter()
    for l, b, r, t in arr:
        cells.update(product(range(l, r), range(b, t)))
    x, y = zip(*cells)
    return max(cells.values()) == 1 and len(cells) == (max(x) - min(x) + 1) * (
        max(y) - min(y) + 1
    )


def itinerary(tickets):
    def walk(path, left):
        if not left:
            return path
        for i, (u, v) in enumerate(left):
            if u != path[-1]:
                continue
            ans = walk(path + [v], left[:i] + left[i + 1 :])
            if ans:
                return ans

    return walk(["JFK"], sorted(tickets))


@lru_cache(None)
def guessing(a, b):
    if a >= b:
        return 0
    return min(i + max(guessing(a, i - 1), guessing(i + 1, b)) for i in range(a, b + 1))


@lru_cache(None)
def replaces(x):
    if x == 1:
        return 0
    if x % 2:
        return 1 + min(replaces(x + 1), replaces(x - 1))
    return 1 + replaces(x // 2)


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n in (303, 307, 355):
        got = want = design(t, n, fn, args)
    elif n == 324:
        arr = a[:]
        t.assertIsNone(fn(arr))
        t.assertCountEqual(arr, a)
        for i in range(1, len(arr)):
            t.assertTrue(arr[i] > arr[i - 1] if i % 2 else arr[i] < arr[i - 1])
        return
    elif n == 328:
        head, items = linked(a)
        out = collect(fn(head))
        t.assertEqual(out, items[::2] + items[1::2])
        got = [v.val for v in out]
        want = a[::2] + a[1::2]
    elif n == 337:
        root = tree(a)
        got = fn(root)
        want = max(
            sum(p.val for p in g)
            for g in subsets(nodes(root))
            if not any(p.left in g or p.right in g for p in g)
        )
    elif n == 344:
        got = a[:]
        t.assertIsNone(fn(got))
        want = a[::-1]
    else:
        got = fn(*deepcopy(args))
        if n == 301:
            possible = {"".join(g) for g in subsets(a) if valid(g)}
            size = max(map(len, possible))
            want = [s for s in possible if len(s) == size]
        elif n == 306:
            want = plus_nums(a, [])
        elif n == 309:

            @lru_cache(None)
            def gain(start):
                return max(
                    [0]
                    + [
                        a[j] - a[i] + gain(j + 2)
                        for i, j in combinations(range(start, len(a)), 2)
                    ]
                )

            want = gain(0)
        elif n == 310:
            adj = [[] for _ in range(a)]
            for u, v in args[1]:
                adj[u].append(v)
                adj[v].append(u)

            def h(i, p):
                return 1 + max([0] + [h(v, i) for v in adj[i] if v != p])

            height = [h(i, -1) for i in range(a)]
            want = [i for i in range(a) if height[i] == min(height)]
        elif n == 312:

            @lru_cache(None)
            def coins(seq):
                b = (1,) + seq + (1,)
                return max(
                    [0]
                    + [
                        b[i] * b[i + 1] * b[i + 2] + coins(seq[:i] + seq[i + 1 :])
                        for i in range(len(seq))
                    ]
                )

            want = coins(tuple(a))
        elif n == 313:
            seen = {1}
            heap = [1]
            for _ in range(a):
                want = heapq.heappop(heap)
                for p in args[1]:
                    if want * p not in seen:
                        heapq.heappush(heap, want * p)
                        seen.add(want * p)
        elif n == 315:
            want = [sum(y < x for y in a[i + 1 :]) for i, x in enumerate(a)]
        elif n == 316:
            want = min(
                "".join(g) for g in combinations(a, len(set(a))) if set(g) == set(a)
            )
        elif n == 319:
            want = sum(
                sum(i % j == 0 for j in range(1, i + 1)) % 2 for i in range(1, a + 1)
            )
        elif n == 321:

            @lru_cache(None)
            def solve(i, j, k):
                if k == 0:
                    return []
                return max(
                    [
                        [a[u]] + solve(u + 1, j, k - 1)
                        for u in range(i, len(a))
                        if len(a) - u + len(args[1]) - j >= k
                    ]
                    + [
                        [args[1][v]] + solve(i, v + 1, k - 1)
                        for v in range(j, len(args[1]))
                        if len(a) - i + len(args[1]) - v >= k
                    ]
                )

            want = solve(0, 0, args[2])
        elif n in (326, 342):
            want = a in [(3 if n == 326 else 4) ** j for j in range(20)]
        elif n == 327:
            want = sum(
                args[1] <= sum(a[l:r]) <= args[2]
                for l, r in combinations(range(len(a) + 1), 2)
            )
        elif n == 330:
            want = patch_min(*args)
        elif n == 331:
            seq = a.split(",")
            while True:
                for i in range(2, len(seq)):
                    if seq[i] == seq[i - 1] == "#" and seq[i - 2] != "#":
                        seq[i - 2 : i + 1] = ["#"]
                        break
                else:
                    break
            want = seq == ["#"]
        elif n == 332:
            want = itinerary(a)
        elif n == 334:
            want = any(x < y < z for x, y, z in combinations(a, 3))
        elif n == 335:
            want = crossing(a)
        elif n == 336:
            want = [
                [i, j]
                for i, j in permutations(range(len(a)), 2)
                if a[i] + a[j] == (a[i] + a[j])[::-1]
            ]
        elif n == 345:
            vowels = [c for c in a if c.lower() in "aeiou"]
            want = "".join(vowels.pop() if c.lower() in "aeiou" else c for c in a)
        elif n == 349:
            want = [v for v in set(a) if v in args[1]]
        elif n == 354:

            def chain(w, h):
                return max([0] + [1 + chain(x, y) for x, y in a if w < x and h < y])

            want = chain(0, 0)
        elif n == 357:
            want = sum(len(str(x)) == len(set(str(x))) for x in range(10**a))
        elif n == 363:
            want = max(
                v
                for i, j in combinations(range(len(a) + 1), 2)
                for k, l in combinations(range(len(a[0]) + 1), 2)
                if (v := sum(sum(row[k:l]) for row in a[i:j])) <= args[1]
            )
        elif n == 367:
            want = math.isqrt(a) ** 2 == a
        elif n == 368:

            def ok(g):
                return all(x % y == 0 or y % x == 0 for x, y in combinations(g, 2))

            t.assertTrue(set(got) <= set(a) and len(got) == len(set(got)) and ok(got))
            t.assertEqual(len(got), max(len(g) for g in subsets(a) if ok(g)))
            return
        elif n == 371:
            want = sum(args)
        elif n == 372:
            want = pow(a, int("".join(map(str, args[1]))), 1337)
        elif n == 375:
            want = guessing(1, a)
        elif n == 376:

            def wig(g):
                return (len(g) < 2 or g[1] != g[0]) and all(
                    (z - y) * (y - x) < 0 for x, y, z in zip(g, g[1:], g[2:])
                )

            want = max(len(g) for g in subsets(a) if wig(g))
        elif n == 378:
            want = sorted(sum(a, []))[args[1] - 1]
        elif n == 383:
            want = not (Counter(a) - Counter(args[1]))
        elif n == 386:
            want = sorted(range(1, a + 1), key=str)
        elif n == 387:
            want = next((i for i, c in enumerate(a) if a.count(c) == 1), -1)
        elif n == 389:
            want = next(iter(Counter(args[1]) - Counter(a)))
        elif n == 390:
            left = True
            data = list(range(1, a + 1))
            while len(data) > 1:
                data = data[1::2] if left else data[::-1][1::2][::-1]
                left = not left
            want = data[0]
        elif n == 391:
            want = rectangle(a)
        elif n == 392:
            want = re.search(".*".join(a), args[1]) is not None
        elif n == 393:
            bits = "".join(format(b, "08b") for b in a)
            want = (
                re.fullmatch(
                    r"(?:0.{7}|110.{5}10.{6}|1110.{4}(?:10.{6}){2}|11110.{3}(?:10.{6}){3})+",
                    bits,
                )
                is not None
            )
        elif n == 395:
            want = max(
                [0]
                + [
                    j - i
                    for i, j in combinations(range(len(a) + 1), 2)
                    if min(Counter(a[i:j]).values()) >= args[1]
                ]
            )
        elif n == 396:
            want = max(
                sum(i * x for i, x in enumerate(a[j:] + a[:j])) for j in range(len(a))
            )
        elif n == 397:
            want = replaces(a)
        else:
            raise AssertionError(n)
    norm = sorted if n in (301, 310, 336, 349) else lambda x: x
    t.assertEqual(norm(got), norm(want))
    if expected is not None:
        t.assertEqual(norm(got), norm(expected))


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def word(k, letters="abc"):
        return "".join(r.choices(letters, k=k))

    if n == 301:
        for seq in product("()", repeat=7):
            yield ["".join(seq)]
    if n == 306:
        for s in (
            "000",
            "101",
            "0235813",
            "1023",
            "11235813213455",
            "1101111",
            "0001",
            "011235",
        ):
            yield [s]
    if n == 324:
        for a in [
            [1],
            [2, 1, 2, 1],
            [4, 5, 5, 6],
            [1, 1, 1, 2, 2],
            [5000, 0, 5000, 0, 1],
        ]:
            yield [a]
    if n in (326, 342):
        for j in range(20 if n == 326 else 16):
            yield [(3 if n == 326 else 4) ** j]
    if n == 335:
        for row in product(range(1, 4), repeat=6):
            yield [list(row)]
    if n == 336:
        yield [["", "aa", "a", "aaa", "ab", "ba", "aba", "bab", "baba", "aaba"]]
        yield [["".join(w) for i in range(5) for w in product("ab", repeat=i)]]
        yield [["a" * k for k in (300, 1, 16, 20, 120, 80, 0, 215)]]
    if n == 357:
        for i in range(6):
            yield [i]
        return
    if n == 367:
        for i in (1, 2, 10, 100, 46340):
            for x in (i * i, i * i + 1):
                yield [x]
    if n == 372:
        yield [2147483647, [9] * 2000]
    if n == 397:
        for i in range(1, 1001):
            yield [i]
        yield [2147483647]
    for i in range(75):
        k = ri(1, 10)

        def vals(length):
            return [ri(-11, 11) for _ in range(length)]

        if n == 301:
            yield [word(k, "()()ab")]
        elif n in (303, 307):
            ops = ["NumArray"]
            params = [[vals(k)]]
            for _ in range(35):
                if n == 307 and ri(0, 1):
                    ops.append("update")
                    params.append([ri(0, k - 1), ri(-10, 10)])
                else:
                    ops.append("sumRange")
                    params.append(sorted(r.choices(range(k), k=2)))
            yield [ops, params]
        elif n == 306:
            if i % 2:
                xs = [ri(0, 19), ri(0, 19)]
                for _ in range(ri(1, 5)):
                    xs.append(sum(xs[-2:]))
                yield ["".join(map(str, xs))]
            else:
                yield [word(k, "00123456")]
        elif n == 309:
            yield [[ri(1, 22) for _ in range(k)]]
        elif n == 310:
            yield [k, [[j, r.randrange(j)] for j in range(1, k)]]
        elif n == 312:
            yield [[ri(0, 8) for _ in range(ri(1, 8))]]
        elif n == 313:
            yield [ri(1, 15), sorted(r.sample([2, 3, 5, 7, 11], ri(3, 5)))]
        elif n in (315, 328, 334, 376, 396):
            yield [vals(k)]
        elif n in (316, 387):
            yield [word(k)]
        elif n == 319:
            yield [ri(0, 100)]
        elif n == 321:

            def num():
                return [ri(1, 3)] + [ri(0, 3) for _ in range(ri(0, 4))]

            a, b = num(), num()
            yield [a, b, ri(1, len(a) + len(b))]
        elif n == 324:
            arr = [ri(0, 2) if j % 2 == 0 else ri(3, 6) for j in range(k)]
            r.shuffle(arr)
            yield [arr]
        elif n in (326, 342):
            yield [ri(-100, 3000)]
        elif n == 327:
            yield [vals(k), *sorted(vals(2))]
        elif n == 330:
            yield [sorted(ri(1, 9) for _ in range(k)), ri(1, 12)]
        elif n == 331:

            def ser(d):
                if not d or r.random() < 0.4:
                    return ["#"]
                return [str(ri(0, 99))] + ser(d - 1) + ser(d - 1)

            s = ser(5)
            if i % 2:
                s.insert(r.randrange(len(s)), r.choice(["1", "#"]))
            yield [",".join(s)]
        elif n == 332:
            cities = ["JFK"]
            for j in range(ri(1, 7)):
                cities.append(
                    r.choice(
                        [c for c in ["JFK", "SFO", "ATL", "ORD"] if c != cities[-1]]
                    )
                )
            tickets = [list(p) for p in zip(cities, cities[1:])]
            r.shuffle(tickets)
            yield [tickets]
        elif n == 335:
            yield [[ri(1, 12) for _ in range(k)]]
        elif n == 336:
            words = list(dict.fromkeys(word(ri(0, 6), "ab") for _ in range(20)))
            r.shuffle(words)
            yield [words]
        elif n == 337:
            yield [random_bst(r, k)]
        elif n == 344:
            yield [list(word(k))]
        elif n == 345:
            yield [word(k, "abeciiOAUwz ")]
        elif n == 349:
            yield [vals(k), vals(ri(1, 10))]
        elif n == 354:
            yield [[[ri(1, 8), ri(1, 8)] for j in range(k)]]
        elif n == 355:
            ops = ["Twitter"]
            params = [[]]
            for j in range(90):
                op = r.choice(["postTweet"] * 4 + ["getNewsFeed", "follow", "unfollow"])
                u, v = r.sample(range(1, 5), 2)
                coords = (
                    [u, j + 1]
                    if op == "postTweet"
                    else [u]
                    if op == "getNewsFeed"
                    else [u, v]
                )
                ops.append(op)
                params.append(coords)
            yield [ops, params]
        elif n == 363:
            w = ri(1, 5)
            matrix = [vals(w) for _ in range(ri(1, 6))]
            yield [matrix, ri(min(map(min, matrix)), 18)]
        elif n == 367:
            yield [ri(1, 2147483647)]
        elif n == 368:
            yield [r.sample(range(1, 21), k)]
        elif n == 371:
            yield [ri(-1000, 1000), ri(-1000, 1000)]
        elif n == 372:
            yield [ri(1, 2147483647), [ri(1, 9)] + [ri(0, 9) for _ in range(k)]]
        elif n == 375:
            yield [ri(1, 23)]
        elif n == 378:
            rows = [sorted(vals(k)) for _ in range(k)]
            yield [[sorted(col) for col in zip(*rows)], ri(1, k * k)]
        elif n == 383:
            yield [word(k), word(ri(1, 15))]
        elif n == 386:
            yield [ri(1, 1500)]
        elif n == 389:
            a = word(k)
            vals2 = list(a + word(1))
            r.shuffle(vals2)
            yield [a, "".join(vals2)]
        elif n == 390:
            yield [ri(1, 700)]
        elif n == 391:

            def rect():
                l, u = sorted(r.sample(range(-5, 7), 2))
                b, v = sorted(r.sample(range(-5, 7), 2))
                return [l, b, u, v]

            if i % 3 == 0:
                yield [[[j, 0, j + 1, 2] for j in range(k)]]
            else:
                yield [[rect() for _ in range(k)]]
        elif n == 392:
            yield [word(ri(0, 6)), word(k)]
        elif n == 393:
            if i % 2:
                yield [list(word(k, "abc汉字π😀").encode())]
            else:
                yield [[ri(0, 255) for j in range(k)]]
        elif n == 395:
            yield [word(k), ri(1, 5)]
        elif n == 397:
            yield [ri(1, 2**31 - 1)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        301,
        303,
        306,
        307,
        309,
        310,
        312,
        313,
        315,
        316,
        319,
        321,
        324,
        326,
        327,
        328,
        330,
        331,
        332,
        334,
        335,
        336,
        337,
        342,
        344,
        345,
        349,
        354,
        355,
        357,
        363,
        367,
        368,
        371,
        372,
        375,
        376,
        378,
        383,
        386,
        387,
        389,
        390,
        391,
        392,
        393,
        395,
        396,
        397,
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
