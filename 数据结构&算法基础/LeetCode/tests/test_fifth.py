"""Independent examples and randomized checks for 401–500."""

import sys, unittest, random, math, re, statistics, ipaddress
from collections import Counter, deque
from copy import deepcopy
from itertools import combinations, permutations, product, groupby
from pathlib import Path
from functools import lru_cache

from local_batch import Batch
from test_hot100 import tree, nodes, TreeNode
from test_lcr_a import random_bst

BATCH = Batch("fifth", dict(TreeNode=TreeNode))
DIGITS = "zero one two three four five six seven eight nine".split()
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def subsets(a):
    for i in range(len(a) + 1):
        yield from combinations(a, i)


def grid_reach(a, src, predicate):
    m, n = len(a), len(a[0])
    seen = set(src)
    q = deque(src)
    while q:
        i, j = q.popleft()
        for u, v in DIRS:
            x, y = i + u, j + v
            if (
                0 <= x < m
                and 0 <= y < n
                and (x, y) not in seen
                and predicate(a[i][j], a[x][y])
            ):
                q.append((x, y))
                seen.add((x, y))
    return seen


def grid(n, a):
    h, w = len(a), len(a[0])
    coords = list(product(range(h), range(w)))
    if n == 407:
        total = 0
        for level in range(1, 1 + max(map(max, a))):
            border = [
                (i, j)
                for i, j in coords
                if a[i][j] < level and (i in (0, h - 1) or j in (0, w - 1))
            ]
            reached = grid_reach(a, border, lambda u, v: v < level)
            total += sum(a[i][j] < level and (i, j) not in reached for i, j in coords)
        return total
    if n == 417:
        out = []
        for x in coords:
            area = grid_reach(a, [x], lambda u, v: u >= v)
            if any(i == 0 or j == 0 for i, j in area) and any(
                i == h - 1 or j == w - 1 for i, j in area
            ):
                out.append(list(x))
        return out
    if n == 419:
        remain = {(i, j) for i, j in coords if a[i][j] == "X"}
        cnt = 0
        while remain:
            p = next(iter(remain))
            remain -= grid_reach(a, [p], lambda u, v: v == "X")
            cnt += 1
        return cnt
    if n == 463:
        land = {(i, j) for i, j in coords if a[i][j]}
        return sum((i + u, j + v) not in land for i, j in land for u, v in DIRS)
    if n == 498:
        return [
            a[i][j]
            for i, j in sorted(
                coords, key=lambda p: (sum(p), p[0] if sum(p) % 2 else -p[0])
            )
        ]
    raise AssertionError(n)


def edit_oracle(s):
    # Optimize deletions over whole runs by knapsack instead of residue-class greed.
    need = 3 - sum(
        any(fun(c) for c in s) for fun in (str.isdigit, str.islower, str.isupper)
    )
    if len(s) < 6:
        return max(6 - len(s), need)
    remove = max(0, len(s) - 20)
    dp = [0] + [999] * remove
    for _, seq in groupby(s):
        length = len(list(seq))
        dp = [
            min(dp[i - x] + (length - x) // 3 for x in range(min(i, length) + 1))
            for i in range(remove + 1)
        ]
    return remove + max(dp[-1], need)


def cache_check(t, n, fn, ops, params):
    inst = fn(*params[0])
    table = {}
    counts = Counter()
    got = [None]
    for time, (op, args) in enumerate(zip(ops[1:], params[1:], strict=True)):
        value = getattr(inst, op)(*args)
        want = None
        if n == 432:
            if op == "inc":
                counts[args[0]] += 1
            elif op == "dec":
                counts[args[0]] -= 1
                if not counts[args[0]]:
                    del counts[args[0]]
            elif counts:
                t.assertIn(value, counts)
                extreme = max if op == "getMaxKey" else min
                t.assertEqual(counts[value], extreme(counts.values()))
                want = value
            else:
                want = ""
        else:
            cap = params[0][0]
            k = args[0]
            if op == "get":
                want = -1
                if k in table:
                    want, c, last = table[k]
                    table[k] = (want, c + 1, time)
            elif k in table:
                v, c, last = table[k]
                table[k] = (args[1], c + 1, time)
            elif cap:
                if len(table) == cap:
                    del table[min(table, key=lambda x: table[x][1:])]
                table[k] = (args[1], 1, time)
        t.assertEqual(value, want)
        got.append(value)
    return got


def ring(a):
    for start in range(len(a)):
        seen = {}
        x = start
        while a[x] * a[start] > 0 and x not in seen:
            seen[x] = len(seen)
            x = (x + a[x]) % len(a)
        if x in seen and len(seen) - seen[x] > 1:
            return True
    return False


def smallest_base(target):
    for b in range(2, math.isqrt(target) + 1):
        x = target
        while x and x % b == 1:
            x //= b
        if x == 0:
            return b
    return target - 1


def zuma(board, hand):
    # Direct breadth first search with no rules about placement.
    def remove(s):
        while s:
            b = "".join(
                chunk for _, vals in groupby(s) if len(chunk := "".join(vals)) < 3
            )
            if b == s:
                break
            s = b
        return s

    first = (board, "".join(sorted(hand)))
    todo = deque([first])
    known = {first}
    while todo:
        b, h = todo.popleft()
        if not b:
            return len(hand) - len(h)
        for c in set(h):
            rest = h.replace(c, "", 1)
            for i in range(len(b) + 1):
                state = remove(b[:i] + c + b[i:]), rest
                if state not in known:
                    known.add(state)
                    todo.append(state)
    return -1


def check(t, n, fn, args, expected, public):
    a = args[0]
    if n == 404:
        root = tree(a)
        got = fn(root)
        want = sum(
            p.left.val
            for p in nodes(root)
            if p.left and not p.left.left and not p.left.right
        )
    elif n in (432, 460):
        got = want = cache_check(t, n, fn, *args)
    elif n == 450:
        root = tree(a)
        before = [p.val for p in nodes(root, "in")]
        result = fn(root, args[1])
        got = [p.val for p in nodes(result, "in")]
        want = [x for x in before if x != args[1]]
        if expected is not None:
            expected = [p.val for p in nodes(tree(expected), "in")]
    elif n == 443:
        result = a[:]
        got = fn(result)
        chunks = ["".join(seq) for _, seq in groupby(a)]
        actual = "".join(s[0] + (str(len(s)) if len(s) > 1 else "") for s in chunks)
        want = len(actual)
        t.assertEqual(result[:got], list(actual))
    else:
        got = fn(*deepcopy(args))
        if n == 401:
            want = []
            for subset in combinations(range(10), a):
                m = sum(1 << i for i in subset if i < 6)
                h = sum(1 << (i - 6) for i in subset if i >= 6)
                if h < 12 and m < 60:
                    want.append(f"{h}:{m:02d}")
        elif n == 402:
            want = (
                min("".join(g) for g in combinations(a, len(a) - args[1])).lstrip("0")
                or "0"
            )
        elif n == 403:

            @lru_cache(None)
            def reach(i, d):
                return i == len(a) - 1 or any(
                    abs(a[j] - a[i] - d) <= 1 and reach(j, a[j] - a[i])
                    for j in range(i + 1, len(a))
                )

            want = reach(0, 0)
        elif n == 405:
            want = format(a % (2**32), "x")
        elif n == 406:
            t.assertCountEqual(got, a)
            for i, (h, k) in enumerate(got):
                t.assertEqual(sum(v >= h for v, _ in got[:i]), k)
            if expected is not None:
                t.assertEqual(got, expected)
            return
        elif n in (407, 417, 419, 463, 498):
            want = grid(n, a)
        elif n == 409:
            pairs = sum(x // 2 for x in Counter(a).values())
            want = 2 * pairs + (2 * pairs < len(a))
        elif n == 410:
            want = min(
                max(sum(a[l:r]) for l, r in zip((0,) + cuts, cuts + (len(a),)))
                for cuts in combinations(range(1, len(a)), args[1] - 1)
            )
        elif n == 412:
            want = [
                "FizzBuzz"
                if x % 15 == 0
                else "Fizz"
                if x % 3 == 0
                else "Buzz"
                if x % 5 == 0
                else str(x)
                for x in range(1, a + 1)
            ]
        elif n in (413, 446):
            if n == 413:
                seqs = [a[l:r] for l, r in combinations(range(len(a) + 1), 2)]
            else:
                seqs = subsets(a)
            want = sum(
                len(g) >= 3 and len({y - x for x, y in zip(g, g[1:])}) == 1
                for g in seqs
            )
        elif n == 414:
            want = sorted(set(a))[-3] if len(set(a)) >= 3 else max(a)
        elif n == 415:
            want = str(sum(map(int, args)))
        elif n == 420:
            want = edit_oracle(a)
        elif n == 423:
            t.assertEqual(got, "".join(sorted(got)))
            t.assertEqual(Counter("".join(DIGITS[int(d)] for d in got)), Counter(a))
            want = got
        elif n == 424:
            want = max(
                r - l
                for l, r in combinations(range(len(a) + 1), 2)
                if r - l - max(Counter(a[l:r]).values()) <= args[1]
            )
        elif n == 433:
            start, end, bank = args
            distance = {start: 0}
            for i in range(len(bank)):
                for x in bank:
                    for p in list(distance):
                        if sum(a != b for a, b in zip(x, p)) == 1:
                            distance[x] = min(distance.get(x, 999), distance[p] + 1)
            want = distance.get(end, -1)
        elif n == 434:
            want = len(a.split())
        elif n == 435:
            want = len(a) - max(
                len(g)
                for g in subsets(sorted(a))
                if all(x[1] <= y[0] for x, y in zip(g, g[1:]))
            )
        elif n == 436:
            want = [
                min(((u, i) for i, (u, v) in enumerate(a) if u >= r), default=(0, -1))[
                    1
                ]
                for l, r in a
            ]
        elif n == 440:
            want = sorted(range(1, a + 1), key=str)[args[1] - 1]
        elif n == 441:
            want = math.floor(math.sqrt(2 * a + 0.25) - 0.5)
        elif n == 442:
            want = [x for x, c in Counter(a).items() if c == 2]
        elif n == 447:
            want = sum(
                (x - s) ** 2 + (y - t) ** 2 == (x - u) ** 2 + (y - v) ** 2
                for (x, y), (s, t), (u, v) in permutations(a, 3)
            )
        elif n == 448:
            want = list(set(range(1, len(a) + 1)) - set(a))
        elif n == 452:
            want = min(
                len(g)
                for g in subsets(set(x[1] for x in a))
                if all(any(l <= v <= r for v in g) for l, r in a)
            )
        elif n == 453:
            b = a[:]
            want = 0
            while len(set(b)) > 1:
                x = b.index(max(b))
                b = [v + (j != x) for j, v in enumerate(b)]
                want += 1
        elif n == 454:
            want = sum(sum(row) == 0 for row in product(*args))
        elif n == 455:

            @lru_cache(None)
            def assign(i, cookies):
                if i == len(a):
                    return 0
                return max(
                    [assign(i + 1, cookies)]
                    + [
                        1 + assign(i + 1, cookies[:j] + cookies[j + 1 :])
                        for j, x in enumerate(cookies)
                        if x >= a[i]
                    ]
                )

            want = assign(0, tuple(args[1]))
        elif n == 456:
            want = any(x < z < y for x, y, z in combinations(a, 3))
        elif n == 457:
            want = ring(a)
        elif n == 458:
            want = next(x for x in range(12) if (1 + args[2] // args[1]) ** x >= a)
        elif n == 459:
            want = any(a == a[:j] * (len(a) // j) for j in range(1, len(a)))
        elif n == 461:
            want = bin(a ^ args[1]).count("1")
        elif n == 462:
            want = min(sum(abs(v - x) for v in a) for x in a)
        elif n == 464:

            @lru_cache(None)
            def play(avail, target):
                return any(
                    x >= target or not play(avail[:i] + avail[i + 1 :], target - x)
                    for i, x in enumerate(avail)
                )

            want = sum(range(1, a + 1)) >= args[1] and play(
                tuple(range(1, a + 1)), args[1]
            )
        elif n == 466:
            _, n1, s2, n2 = args
            target = s2 * n2
            j = 0
            for c in a * n1:
                if c == target[j % len(target)]:
                    j += 1
            want = j // len(target)
        elif n == 467:
            letters = "abcdefghijklmnopqrstuvwxyz" * (len(a) + 1)
            want = len(
                {
                    a[i:j]
                    for i, j in combinations(range(len(a) + 1), 2)
                    if a[i:j] in letters
                }
            )
        elif n == 468:
            try:
                addr = ipaddress.ip_address(a)
                want = (
                    "IPv4"
                    if addr.version == 4
                    else "IPv6"
                    if a.count(":") == 7 and "::" not in a and "." not in a
                    else "Neither"
                )
            except ValueError:
                want = "Neither"
        elif n == 472:
            options = set(a)

            def good(w):
                @lru_cache(None)
                def can(x):
                    return not x or any(
                        x.startswith(v) and can(x[len(v) :]) for v in options if v != w
                    )

                return can(w)

            want = [w for w in a if good(w)]
        elif n == 473:
            size = sum(a) // 4

            def add(i, bins):
                if i == len(a):
                    return True
                return any(
                    x + a[i] <= size
                    and add(i + 1, bins[:j] + [x + a[i]] + bins[j + 1 :])
                    for j, x in enumerate(bins)
                )

            want = sum(a) % 4 == 0 and add(0, [0] * 4)
        elif n == 474:
            want = max(
                len(g)
                for g in subsets(a)
                if "".join(g).count("0") <= args[1] and "".join(g).count("1") <= args[2]
            )
        elif n == 475:
            want = max(min(abs(x - v) for v in args[1]) for x in a)
        elif n == 476:
            want = int("".join("1" if c == "0" else "0" for c in bin(a)[2:]), 2)
        elif n == 477:
            want = sum(bin(x ^ y).count("1") for x, y in combinations(a, 2))
        elif n == 479:
            witness = [
                9,
                9009,
                906609,
                99000099,
                9966006699,
                999000000999,
                99956644665999,
                9999000000009999,
            ][a - 1]
            t.assertEqual(str(witness), str(witness)[::-1])
            t.assertTrue(
                any(
                    witness % i == 0 and 10 ** (a - 1) <= witness // i < 10**a
                    for i in range(10**a - 1, math.isqrt(witness) - 1, -1)
                )
            )
            want = witness % 1337
        elif n == 480:
            want = [
                statistics.median(a[i : i + args[1]])
                for i in range(len(a) - args[1] + 1)
            ]
        elif n == 481:
            digits = "122"
            i = 2
            while len(digits) < a:
                digits += str(3 - int(digits[-1])) * int(digits[i])
                i += 1
            want = digits[:a].count("1")
        elif n == 482:
            rev = a.replace("-", "")[::-1].upper()
            k = args[1]
            want = "-".join(rev[i : i + k] for i in range(0, len(rev), k))[::-1]
        elif n == 483:
            want = expected if public else str(smallest_base(int(a)))
        elif n == 485:
            want = max(map(len, "".join(map(str, a)).split("0")))
        elif n == 486:

            @lru_cache(None)
            def win(data):
                if len(data) == 1:
                    return data[0]
                return sum(data) - min(win(data[1:]), win(data[:-1]))

            want = win(tuple(a)) * 2 >= sum(a)
        elif n == 488:
            want = expected if public else zuma(*args)
        elif n == 491:
            want = [
                list(g) for g in set(subsets(a)) if len(g) > 1 and sorted(g) == list(g)
            ]
        elif n == 492:
            want = min(
                ([a // j, j] for j in range(1, math.isqrt(a) + 1) if a % j == 0),
                key=lambda p: p[0] - p[1],
            )
        elif n == 493:
            want = sum(x > 2 * y for x, y in combinations(a, 2))
        elif n == 495:
            want = len({i for start in a for i in range(start, start + args[1])})
        elif n == 496:
            want = [
                next((v for v in args[1][args[1].index(x) + 1 :] if v > x), -1)
                for x in a
            ]
        elif n == 500:
            want = [w for w in a if any(set(w.lower()) <= set(row) for row in ROWS)]
        else:
            raise AssertionError(n)
    norm = sorted if n in (401, 417, 442, 448, 472, 491) else lambda x: x
    t.assertEqual(norm(got), norm(want))
    if expected is not None:
        t.assertEqual(norm(got), norm(expected))


def generate(n):
    r = random.Random(n)
    ri = r.randint

    def word(k, letters="abc"):
        return "".join(r.choices(letters, k=k))

    def arr(k):
        return [ri(-7, 7) for j in range(k)]

    if n == 401:
        for i in range(11):
            yield [i]
        return
    if n == 405:
        for x in (0, 1, -1, 2147483647, -2147483648):
            yield [x]
    if n == 420:
        for x in (
            "a" * 50,
            "!" * 19,
            "xy" * 23,
            "a" * 21 + "A" * 7 + "1" * 13,
            "...aA",
            "aaa111",
            "aaaaaa",
            "aaaB1",
            "A1a",
        ):
            yield [x]
    if n == 479:
        for a in range(1, 9):
            yield [a]
        return
    if n == 480:
        for a in (
            [3, 2],
            [2, 3],
            [1] * 140,
            list(range(300)),
            list(range(300, 0, -1)),
            [2**31 - 1, -(2**31)] * 55,
        ):
            for k in range(1, min(11, len(a)) + 1):
                yield [a, k]
    if n == 488:
        for b, h in [("RRWWRRBBRR", "WB"), ("RRYGGYYGGRRYY", "G"), ("BBYBYY", "BBY")]:
            yield [b, h]
    for i in range(65 if n != 480 else 600):
        k = ri(1, 9)
        if n == 402:
            yield [r.choice("123") + word(k - 1, "001234"), ri(1, k)]
        elif n == 403:
            yield [[0] + sorted(r.sample(range(1, 18), k))]
        elif n == 404:
            yield [random_bst(r, k)]
        elif n in (405, 441, 461, 476):
            yield [
                ri(-(2**31) if n == 405 else 1, 2**31 - 1)
                for _ in range(2 if n == 461 else 1)
            ]
        elif n == 406:
            heights = [ri(1, 7) for _ in range(ri(1, 50))]
            people = [
                [h, sum(x >= h for x in heights[:j])] for j, h in enumerate(heights)
            ]
            r.shuffle(people)
            yield [people]
        elif n in (407, 417, 498):
            width = ri(1, 6)
            yield [[[ri(0, 8) for x in range(width)] for _ in range(ri(1, 6))]]
        elif n == 409:
            yield [word(k, "aAAbBC")]
        elif n == 410:
            yield [[ri(0, 13) for _ in range(k)], ri(1, k)]
        elif n == 412:
            yield [ri(1, 80)]
        elif n in (413, 414, 446, 453, 456, 462, 493):
            yield [arr(k)]
        elif n == 415:
            yield [str(ri(0, 10**k)), str(ri(0, 10**30))]
        elif n == 419:
            h, w = ri(1, 9), ri(1, 10)
            cells = [["."] * w for _ in range(h)]
            for j in range(0, h, 2):
                cells[j] = r.choices("X.", k=w)
            if i % 2:
                cells = [list(line) for line in zip(*cells)]
            yield [cells]
        elif n == 420:
            yield ["".join(r.choice("bA0!") * ri(1, 9) for _ in range(k))[:50]]
        elif n == 423:
            data = list("".join(r.choices(DIGITS, k=k)))
            r.shuffle(data)
            yield ["".join(data)]
        elif n == 424:
            yield [word(k, "ABCD"), ri(0, k)]
        elif n in (432, 460):
            ops = ["AllOne" if n == 432 else "LFUCache"]
            params = [[] if n == 432 else [ri(1, 6)]]
            f = Counter()
            for j in range(120):
                if n == 432:
                    op = r.choice(
                        ["inc", "inc", "getMinKey", "getMaxKey"]
                        + (["dec"] if f else [])
                    )
                    if op == "inc":
                        x = word(1, "abcdf")
                        f[x] += 1
                        param = [x]
                    elif op == "dec":
                        x = r.choice(list(f))
                        f[x] -= 1
                        if not f[x]:
                            del f[x]
                        param = [x]
                    else:
                        param = []
                else:
                    op = r.choice(["get", "put"])
                    param = [ri(1, 9)] if op == "get" else [ri(1, 9), ri(0, 18)]
                ops.append(op)
                params.append(param)
            yield [ops, params]
        elif n == 433:
            a = word(8, "AC")
            options = []
            pos = a
            for _ in range(k):
                j = ri(0, 7)
                pos = pos[:j] + r.choice("ACGT") + pos[j + 1 :]
                options.append(pos)
            yield [a, pos if i % 2 else word(8, "AC"), list(dict.fromkeys(options))]
        elif n == 434:
            yield [word(ri(1, 35), "  abC!,")]
        elif n in (435, 452):
            yield [[sorted(r.sample(range(-12, 12), 2)) for _ in range(k)]]
        elif n == 436:
            yield [[[v, v + ri(0, 12)] for v in r.sample(range(-20, 20), k)]]
        elif n == 440:
            size = ri(1, 3000)
            yield [size, ri(1, size)]
        elif n in (442, 448):
            yield [r.sample(list(range(1, k + 1)) * 2, k)]
        elif n == 443:
            yield [list("".join(r.choice("a1!") * ri(1, 28) for _ in range(k)))]
        elif n == 447:
            yield [
                [list(p) for p in r.sample(list(product(range(-3, 4), repeat=2)), k)]
            ]
        elif n == 450:
            data = random_bst(r, k)
            yield [data, r.choice([x for x in data if x is not None]) if i % 2 else 0]
        elif n == 454:
            yield [arr(min(5, k)) for j in range(4)]
        elif n == 455:
            yield [[ri(1, 10) for _ in range(k)], [ri(1, 8) for _ in range(ri(0, 6))]]
        elif n == 457:
            yield [[x or 1 for x in arr(k)]]
        elif n == 458:
            unit = ri(1, 40)
            yield [ri(1, 1000), unit, ri(unit, 100)]
        elif n == 459:
            yield [word(k) * ri(1, 3)]
        elif n == 463:
            grid = [[0] * k for _ in range(k)]
            x = y = k // 2
            for _ in range(k * k):
                grid[x][y] = 1
                u, v = r.choice(DIRS)
                x = max(0, min(k - 1, x + u))
                y = max(0, min(k - 1, y + v))
            yield [grid]
        elif n == 464:
            yield [k, ri(0, k * (k + 1) // 2 + 5)]
        elif n == 466:
            yield [word(k), ri(1, 30), word(ri(1, 4)), ri(1, 6)]
        elif n == 467:
            yield [word(k, "abcxyz")]
        elif n == 468:
            if i % 3 == 0:
                yield [".".join(str(ri(0, 287)) for _ in range(4))]
            elif i % 3 == 1:
                yield [":".join(format(ri(0, 65535), "x") for _ in range(8))]
            else:
                yield [".".join(word(ri(0, 4), "001ab9") for _ in range(k))]
        elif n == 472:
            yield [list(dict.fromkeys(word(ri(1, 7), "ab") for _ in range(12)))]
        elif n == 473:
            yield [[ri(1, 6) for _ in range(max(4, k))]]
        elif n == 474:
            yield [[word(ri(1, 6), "01") for _ in range(k)], ri(1, 10), ri(1, 10)]
        elif n == 475:
            yield [[ri(1, 39) for _ in range(z)] for z in (k, ri(1, 10))]
        elif n == 477:
            yield [[ri(0, 1023) for _ in range(k)]]
        elif n == 480:
            a = arr(ri(1, 75))
            yield [a, ri(1, len(a))]
        elif n == 481:
            yield [ri(1, 800)]
        elif n == 482:
            yield [word(k, "-1bdSa-"), ri(1, 8)]
        elif n == 483:
            b = ri(2, 21)
            yield [str(ri(3, 9999) if i % 2 else sum(b**p for p in range(ri(3, 6))))]
        elif n == 485:
            yield [[ri(0, 1) for _ in range(k)]]
        elif n == 486:
            yield [[ri(0, 22) for _ in range(k)]]
        elif n == 488:
            board = word(ri(1, 5), "RYB")
            while re.search(r"(.)\1\1", board):
                board = word(ri(1, 5), "RYB")
            yield [board, word(ri(1, 3), "RYB")]
        elif n == 491:
            yield [arr(k)]
        elif n == 492:
            yield [ri(1, 100000)]
        elif n == 495:
            yield [sorted(r.choices(range(15), k=k)), ri(0, 8)]
        elif n == 496:
            a = r.sample(range(1, 18), k)
            yield [r.sample(a, ri(1, k)), a]
        elif n == 500:
            yield [[word(ri(1, 7), "qWEdSagHzXB") for _ in range(k)]]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        401,
        402,
        403,
        404,
        405,
        406,
        407,
        409,
        410,
        412,
        413,
        414,
        415,
        417,
        419,
        420,
        423,
        424,
        432,
        433,
        434,
        435,
        436,
        440,
        441,
        442,
        443,
        446,
        447,
        448,
        450,
        452,
        453,
        454,
        455,
        456,
        457,
        458,
        459,
        460,
        461,
        462,
        463,
        464,
        466,
        467,
        468,
        472,
        473,
        474,
        475,
        476,
        477,
        479,
        480,
        481,
        482,
        483,
        485,
        486,
        488,
        491,
        492,
        493,
        495,
        496,
        498,
        500,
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
