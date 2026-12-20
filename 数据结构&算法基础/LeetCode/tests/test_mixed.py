"""Per-problem independent oracles for constructions, simulation, graphs and dynamic programming."""

import sys, random, math, unittest
from collections import Counter, defaultdict
from itertools import combinations, permutations, product, groupby, pairwise
from functools import cache
from pathlib import Path
from copy import deepcopy

from local_batch import Batch

BATCH = Batch("mixed")


def subsets(a):
    return (b for r in range(len(a) + 1) for b in combinations(a, r))


def grid_edges(g):
    return {
        tuple(sorted((v, g[u][w])))
        for i, r in enumerate(g)
        for j, v in enumerate(r)
        for u, w in ((i - 1, j), (i, j - 1))
        if min(u, w) >= 0
    }


def simulate(n, k, t):
    now = 0
    remaining = n
    side = [0] * k
    ready = [0] * k
    while remaining:
        waiting = [i for i in range(k) if ready[i] <= now and (side[i] or n)]
        if not waiting:
            now += 1
            continue
        i = max(waiting, key=lambda j: (side[j], t[j][0] + t[j][2], j))
        u = side[i] * 2
        now += t[i][u]
        ready[i] = now + t[i][u + 1]
        if side[i]:
            remaining -= 1
        else:
            n -= 1
        side[i] ^= 1
    return now


def shortest(n, edges, start, finish):
    dist = [math.inf] * n
    dist[start] = 0
    for _ in range(n - 1):
        for u, v, w in edges:
            dist[u] = min(dist[u], dist[v] + w)
            dist[v] = min(dist[v], dist[u] + w)
    return dist[finish]


def semipal(s, k):
    def cost(part):
        m = len(part)

        def diff(a):
            return sum(x != y for x, y in zip(a, a[::-1])) // 2

        return min(
            sum(diff(part[j::d]) for j in range(d)) for d in range(1, m) if m % d == 0
        )

    return min(
        sum(cost(s[i:j]) for i, j in pairwise((0,) + p + (len(s),)))
        for p in combinations(range(2, len(s) - 1), k - 1)
        if all(j - i >= 2 for i, j in pairwise((0,) + p + (len(s),)))
    )


def good(s):
    counts = Counter(s)
    chars = sorted(counts)
    ans = len(s)
    for f in range(1, max(counts.values()) + 1):
        for target in product([0, f], repeat=len(chars)):
            delta = {c: counts[c] - x for c, x in zip(chars, target)}
            ans = min(
                ans,
                sum(abs(x) for x in delta.values())
                - sum(
                    min(v, max(0, -delta.get(chr(ord(c) + 1), 0)))
                    for c, v in delta.items()
                    if v > 0
                ),
            )
    return ans


def supers(words):
    chars = sorted(set("".join(words)))
    for size in range(len(chars), 2 * len(chars) + 1):
        out = set()
        for seq in product(chars, repeat=size):
            if len(set(seq)) == len(chars) and all(
                b in seq[seq.index(a) + 1 :] for a, b in words
            ):
                out.add(tuple(seq.count(chr(97 + i)) for i in range(26)))
        if out:
            return out


@cache
def generated_words(mask_length, pattern):
    m = len(pattern)
    chars = sorted(
        set(pattern)
        | {next(c for c in "abcdefghijklmnopqrstuvwxyz" if c not in pattern)}
    )
    answers = {}
    for letters in product(chars, repeat=mask_length + m - 1):
        word = "".join(letters)
        mask = "".join(
            "T" if word.startswith(pattern, i) else "F" for i in range(mask_length)
        )
        answers.setdefault(mask, word)
    return answers


def max_nodes(vals, par):
    total = 0
    for root in range(len(par)):
        ids = [root]
        for i in ids:
            ids.extend(j for j, p in enumerate(par) if p == i)

        def valid(p):
            s = "".join(str(vals[j]) for j in p)
            return len(s) == len(set(s))

        total += max(sum(vals[j] for j in p) for p in subsets(ids) if valid(p))
    return total % 1_000_000_007


def ring(nums, k):
    n = len(nums)
    double = nums + nums

    def score(cuts):
        return sum(
            max(double[i:j]) - min(double[i:j])
            for i, j in pairwise(cuts + (cuts[0] + n,))
        )

    return max(
        score(cuts) for r in range(1, k + 1) for cuts in combinations(range(n), r)
    )


def parity(n, edges):
    g = [[] for _ in range(n)]
    count = 0
    for a, b, w in edges:
        q = [a]
        val = {a: 0}
        for x in q:
            for v, h in g[x]:
                if v not in val:
                    val[v] = val[x] ^ h
                    q.append(v)
        if b not in val or val[b] == w:
            count += 1
            g[a].append((b, w))
            g[b].append((a, w))
    return count


def transform(s, t, rules, costs):
    @cache
    def visit(i):
        if i == len(s):
            return 0
        best = visit(i + 1) if s[i] == t[i] else math.inf
        for (a, b), cost in zip(rules, costs):
            if t.startswith(b, i) and all(
                c == "*" or c == s[i + j] for j, c in enumerate(a)
            ):
                best = min(best, cost + a.count("*") + visit(i + len(b)))
        return best

    result = visit(0) if len(s) == len(t) else math.inf
    return -1 if math.isinf(result) else result


def check(t, n, fn, args, expected, public):
    a = args[0]
    result = fn(*deepcopy(args))
    if n == 2392:
        k, rows, cols = args

        def ordered(pairs):
            return any(
                all(p.index(i) < p.index(j) for i, j in pairs)
                for p in permutations(range(1, k + 1))
            )

        if not result:
            t.assertFalse(ordered(rows) and ordered(cols))
            return
        t.assertEqual(len(result), k)
        t.assertTrue(all(len(row) == k for row in result))
        t.assertCountEqual([v for row in result for v in row if v], range(1, k + 1))
        idx = {v: (i, j) for i, row in enumerate(result) for j, v in enumerate(row)}
        for d, pairs in enumerate([rows, cols]):
            t.assertTrue(all(idx[x][d] < idx[y][d] for x, y in pairs))
        return
    if n == 2532:
        want = simulate(*args)
    elif n == 2610:
        t.assertCountEqual([x for row in result for x in row], a)
        t.assertTrue(all(len(set(row)) == len(row) for row in result))
        want = max(Counter(a).values())
        result = len(result)
    elif n == 2699:
        m, edges, start, end, target = args
        if not result:

            def fill(v):
                return [[x, y, (v if w == -1 else w)] for x, y, w in edges]

            # Increasing one integer weight by 1 changes shortest distance by 0 or 1.
            t.assertFalse(
                shortest(m, fill(1), start, end)
                <= target
                <= shortest(m, fill(2_000_000_000), start, end),
                args,
            )
            return
        t.assertEqual(len(result), len(edges))
        t.assertTrue(all(1 <= w <= 2_000_000_000 for _, _, w in result))
        weights = {tuple(sorted((x, y))): w for x, y, w in result}
        for x, y, w in edges:
            value = weights[tuple(sorted((x, y)))]
            if w != -1:
                t.assertEqual(w, value)
        t.assertEqual(shortest(m, result, start, end), target)
        return
    elif n in (2900, 2901):
        words, groups = args

        def valid(idx):
            return all(
                i < j
                and groups[i] != groups[j]
                and (
                    n == 2900
                    or len(words[i]) == len(words[j])
                    and sum(c != d for c, d in zip(words[i], words[j])) == 1
                )
                for i, j in pairwise(idx)
            )

        t.assertTrue(valid([words.index(w) for w in result]))
        t.assertEqual(
            len(result), max(len(p) for p in subsets(range(len(words))) if valid(p))
        )
        return
    elif n == 2910:
        freq = Counter(a).values()
        want = min(
            sum(
                min(
                    (j for j in range(1, c + 1) if j * b <= c <= j * (b + 1)),
                    default=math.inf,
                )
                for c in freq
            )
            for b in range(1, max(freq) + 1)
        )
    elif n == 2911:
        want = semipal(*args)
    elif n == 2917:
        want = sum(2**i for i in range(31) if sum((v >> i) % 2 for v in a) >= args[1])
    elif n == 2933:
        minutes = defaultdict(list)
        for x, hour in a:
            minutes[x].append(int(hour[:2]) * 60 + int(hour[2:]))
        want = sorted(
            x
            for x, arr in minutes.items()
            if any(max(p) - min(p) < 60 for p in combinations(arr, 3))
        )
        result = sorted(result)
        if expected is not None:
            expected = sorted(expected)
    elif n == 3222:
        x, y = args
        want = "Bob"
        while x >= 1 and y >= 4:
            x -= 1
            y -= 4
            want = "Alice" if want == "Bob" else "Bob"
    elif n == 3273:
        power, weights, health = args

        def cost(order):
            elapsed = value = 0
            for i in order:
                elapsed += math.ceil(health[i] / power)
                value += elapsed * weights[i]
            return value

        want = min(map(cost, permutations(range(len(weights)))))
    elif n == 3311:
        t.assertTrue(len(result) > 0 and len({len(row) for row in result}) == 1)
        t.assertCountEqual([v for row in result for v in row], range(a))
        t.assertEqual(grid_edges(result), set(map(tuple, args[1])))
        return
    elif n == 3389:
        want = good(a)
    elif n == 3435:
        t.assertCountEqual(list(map(tuple, result)), supers(a))
        return
    elif n == 3474:
        want = generated_words(len(a), args[1]).get(a, "")
    elif n == 3575:
        want = max_nodes(*args)
    elif n == 3636:
        want = []
        for l, r, k in args[1]:
            freq = Counter(a[l : r + 1])
            cnt = max(freq.values())
            want.append(min(x for x, c in freq.items() if c == cnt) if cnt >= k else -1)
    elif n == 3639:
        s, order, k = args
        want = -1
        active = set()
        for time, i in enumerate(order):
            active.add(i)
            if (
                sum(
                    any(j in active for j in range(l, r))
                    for l, r in combinations(range(len(s) + 1), 2)
                )
                >= k
            ):
                want = time
                break
    elif n == 3653:
        for l, r, step, v in args[1]:
            for i in range(l, r + 1):
                if (i - l) % step == 0:
                    a[i] = a[i] * v % 1_000_000_007
        want = 0
        for x in a:
            want ^= x
    elif n == 3671:
        want = (
            sum(
                math.gcd(*seq)
                for seq in subsets(a)
                if seq and all(i < j for i, j in pairwise(seq))
            )
            % 1_000_000_007
        )
    elif n == 3680:
        if a <= 4:
            t.assertFalse(result)
        else:
            t.assertCountEqual(list(map(tuple, result)), permutations(range(a), 2))
            t.assertTrue(all(set(x).isdisjoint(y) for x, y in pairwise(result)))
        return
    elif n == 3692:
        d = {x: a.count(x) for x in set(a)}
        most = max(d.values(), key=lambda f: (list(d.values()).count(f), f))
        t.assertCountEqual(result, [x for x in d if d[x] == most])
        return
    elif n == 3710:

        def score(mask):
            return min(
                (
                    abs(x - u) + abs(y - v)
                    for (i, (x, y)), (j, (u, v)) in combinations(enumerate(a), 2)
                    if (mask >> i & 1) == (mask >> j & 1)
                ),
                default=0,
            )

        want = max(score(mask) for mask in range(1, 1 << (len(a) - 1)))
    elif n == 3743:
        want = ring(*args)
    elif n == 3782:
        vals = list(range(1, a + 1))
        while len(vals) > 1:
            vals = vals[::2][::-1]
        want = vals[0]
    elif n == 3823:
        want = list(a)
        for flag in (True, False):
            ids = [i for i, c in enumerate(a) if c.isalpha() == flag]
            for i, j in zip(ids, ids[::-1]):
                want[i] = a[j]
        want = "".join(want)
    elif n == 3887:
        want = parity(*args)
    elif n == 3899:
        sides = sorted(a)
        if sum(sides[:2]) <= sides[2]:
            t.assertEqual(result, [])
            return
        t.assertEqual(len(result), 3)
        t.assertEqual(result, sorted(result))
        t.assertAlmostEqual(sum(result), 180, delta=1e-5)
        for i, angle in enumerate(result):
            x, y, z = sides[i], sides[i - 1], sides[i - 2]
            t.assertAlmostEqual(
                math.cos(math.radians(angle)),
                (y * y + z * z - x * x) / (2 * y * z),
                delta=1e-6,
            )
        return
    elif n == 3933:
        want = sum(
            v > 0
            and not any(
                w > v
                and max(abs(i - x), abs(j - y)) <= v
                and min(abs(i - x), abs(j - y)) != v
                for x, r in enumerate(a)
                for y, w in enumerate(r)
            )
            for i, row in enumerate(a)
            for j, v in enumerate(row)
        )
    elif n == 3943:
        u, v, queries = args
        want = []
        for op in queries:
            if op[0] == 1:
                for i in range(op[1], op[2] + 1):
                    v[i] += op[3]
            else:
                want.append(sum(x + y == op[1] for x in u for y in v))
    elif n in (3963, 3988):
        h, w = args[:2]
        k = 1 if n == 3963 else args[2]
        if not result:
            t.assertLess(math.comb(h + w - 2, h - 1), k)
            return
        t.assertEqual(len(result), h)
        t.assertTrue(all(len(row) == w and set(row) <= {".", "#"} for row in result))
        dp = [1] + [0] * (w - 1)
        for row in result:
            for i, c in enumerate(row):
                dp[i] = 0 if c == "#" else dp[i] + (dp[i - 1] if i else 0)
        t.assertEqual(dp[-1], k)
        return
    elif n == 3966:
        l, r, k = args
        want = sum(
            all(abs(int(x) - int(y)) <= k for x, y in pairwise(str(i)))
            for i in range(l, r + 1)
        )
    elif n == 3984:
        score, neg = max(
            (sum(x if x % k == 0 else -x for x in a[i:j]), -k)
            for k in range(2, max(a) + 2)
            for i, j in combinations(range(len(a) + 1), 2)
        )
        want = (-neg * score) % 1_000_000_007
    elif n == 3992:
        s, x, y = args
        t.assertCountEqual(s, result)
        if x in s and y in s:
            t.assertLess(result.rindex(y), result.index(x))
        return
    elif n == 3995:
        want = transform(*args)
    elif n == 4073:
        want = sum(
            all(len(list(g)) % 2 == 1 for c, g in groupby(p))
            for p in product("ab", repeat=a)
        )
    elif n == 4079:
        m, limit = args
        primes = [
            x
            for x in range(2, m + 1)
            if all(x % p for p in range(2, math.isqrt(x) + 1))
        ]
        t.assertEqual(sorted(set(result)), result)
        t.assertTrue(set(result) <= set(primes) and sum(result) <= limit)
        t.assertEqual(
            len(result),
            max(i for i in range(len(primes) + 1) if sum(primes[:i]) <= limit),
        )
        return
    else:
        raise AssertionError(n)
    t.assertEqual(result, want, args)
    if expected is not None:
        t.assertEqual(result, expected, args)


def generate(n):
    rng = random.Random(26531 + n)
    ri = rng.randint

    def word(size, pool="abc"):
        return "".join(rng.choices(pool, k=size))

    def nums(size, b=12, a=1):
        return [ri(a, b) for _ in range(size)]

    def segment(m):
        return sorted([ri(0, m - 1), ri(0, m - 1)])

    if n == 3474:
        for size in range(1, 6):
            for m in range(1, 4):
                for flags in product("TF", repeat=size):
                    for p in product("ab", repeat=m):
                        yield ["".join(flags), "".join(p)]
        for p in ("abac", "aaab", "abab", "abcb", "aaca"):
            for flags in product("TF", repeat=4):
                yield ["".join(flags), p]
        return
    if n == 3680:
        for m in range(2, 51):
            yield [m]
        return
    if n == 3743:
        for m in range(1, 9):
            for k in range(1, m + 1):
                for _ in range(16):
                    yield [nums(m, 15), k]
        return
    if n == 3782:
        for i in range(1, 2001):
            yield [i]
        return
    if n in (3963, 3988):
        for h, w in product(range(1, 11), repeat=2):
            if n == 3963:
                yield [h, w]
            else:
                for k in range(1, 5):
                    yield [h, w, k]
        return
    if n == 4073:
        for i in range(1, 17):
            yield [i]
        return
    if n == 2933:
        yield [[["y", "0801"], ["y", "0830"], ["y", "0901"]]]
        yield [[["y", "0801"], ["y", "0830"], ["y", "0900"]]]
    for _ in range(
        {2699: 600, 3435: 40, 2911: 145, 3984: 150, 3389: 180, 3273: 62, 3636: 180}.get(
            n, 85
        )
    ):
        m = ri(1, 9)
        if n == 2392:
            k = ri(2, 6)

            def edges():
                return [rng.sample(range(1, k + 1), 2) for _ in range(ri(1, k * 2))]

            yield [k, edges(), edges()]
        elif n == 2532:
            yield [ri(1, 15), m, [nums(4, 7) for _ in range(m)]]
        elif n == 2610:
            yield [nums(ri(1, 100), m)]
        elif n == 2699:
            k = ri(2, 9)
            e = {(ri(0, i - 1), i) for i in range(1, k)}
            e.update(tuple(sorted(rng.sample(range(k), 2))) for i in range(ri(0, 8)))
            pairs = [
                [x, y, rng.choice([-1, -1, -1, 1, 2, 5, 8, 15])] for x, y in sorted(e)
            ]
            rng.shuffle(pairs)
            yield [k, pairs, *rng.sample(range(k), 2), ri(1, 22)]
        elif n in (2900, 2901):
            pool = ["".join(p) for d in range(1, 4) for p in product("abc", repeat=d)]
            yield [rng.sample(pool, m), nums(m, 1, 0) if n == 2900 else nums(m, m)]
        elif n == 2910:
            yield [nums(ri(1, 55), m)]
        elif n == 2911:
            length = ri(2, 14)
            yield [word(length), ri(1, length // 2)]
        elif n == 2917:
            yield [nums(m, 2**31 - 1, 0), ri(1, m)]
        elif n == 2933:

            def access():
                time = ri(0, 220)
                return [word(1), f"{time // 60:02d}{time % 60:02d}"]

            yield [[access() for _ in range(m + 5)]]
        elif n == 3222:
            yield [ri(1, 100), ri(1, 100)]
        elif n == 3273:
            k = ri(1, 7)
            yield [ri(1, 8), nums(k, 100), nums(k, 100)]
        elif n == 3311:
            w = ri(2, 15)
            vals = rng.sample(range(w * m), w * m)
            grid = [vals[i : i + w] for i in range(0, len(vals), w)]
            e = list(map(list, grid_edges(grid)))
            rng.shuffle(e)
            yield [w * m, e]
        elif n == 3389:
            yield [word(ri(1, 37), rng.choice(["abcde", "axyz", "afgkl", "qrs"]))]
        elif n == 3435:
            pool = ["".join(p) for p in product("abc", repeat=2)]
            yield [rng.sample(pool, m)]
        elif n == 3575:
            yield [
                nums(m, rng.choice([9, 100, 1000, 10**8])),
                [-1] + [ri(0, i - 1) for i in range(1, m)],
            ]
        elif n == 3636:
            length = ri(1, 190)
            queries = []
            for _ in range(40):
                l, r = segment(length)
                queries.append([l, r, ri(1, min(6, r - l + 1))])
            yield [nums(length, m * 3), queries]
        elif n == 3639:
            yield [word(m), rng.sample(range(m), m), ri(1, m * (m + 1) // 2 + 3)]
        elif n == 3653:
            length = ri(1, 25)
            yield [
                nums(length, 100000),
                [[*segment(length), ri(1, length), ri(1, 10000)] for _ in range(30)],
            ]
        elif n == 3671:
            yield [nums(ri(1, 11), 80)]
        elif n == 3692:
            yield [word(ri(1, 100), "abcdefghijk")]
        elif n == 3710:
            yield [[nums(2, 5, -5) for _ in range(m + 1)]]
        elif n == 3823:
            yield [word(ri(1, 75), "zbcde!@#$%^&*()")]
        elif n == 3887:
            size = m + 2
            e = list(combinations(range(size), 2))
            yield [size, [[x, y, ri(0, 1)] for x, y in rng.sample(e, ri(1, len(e)))]]
        elif n == 3899:
            yield [nums(3, 100)]
        elif n == 3933:
            w = ri(1, 9)
            yield [[nums(w, ri(1, 7), 0) for _ in range(m)]]
        elif n == 3943:
            length = ri(1, 120)
            queries = [[2, ri(1, 20)]]
            for _ in range(45):
                queries.append(
                    [1, *segment(length), ri(1, 10)] if ri(0, 1) else [2, ri(1, 60)]
                )
            yield [nums(ri(1, 5)), nums(length), queries]
        elif n == 3966:
            low = ri(10, 10**15 - 1000) if m > 4 else ri(10, 1000)
            yield [low, low + ri(0, 500), ri(0, 9)]
        elif n == 3984:
            yield [nums(m, 25)]
        elif n == 3992:
            yield [word(ri(1, 50)), *rng.sample("abcd", 2)]
        elif n == 3995:
            s = word(m, "ab")
            t = word(m, "ab")
            pairs = []
            for _ in range(12):
                l, r = segment(m)
                sub = s[l : r + 1]
                pat = sub[:1] + "".join(
                    rng.choice([c, "*"]) if i < 5 else c for i, c in enumerate(sub[1:])
                )
                pairs.append([pat, t[l : r + 1]])
            yield [s, t, pairs, nums(len(pairs))]
        elif n == 4079:
            yield [ri(1, 230), ri(1, 1000)]
        else:
            raise AssertionError(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        2392,
        2532,
        2610,
        2699,
        2900,
        2901,
        2910,
        2911,
        2917,
        2933,
        3222,
        3273,
        3311,
        3389,
        3435,
        3474,
        3575,
        3636,
        3639,
        3653,
        3671,
        3680,
        3692,
        3710,
        3743,
        3782,
        3823,
        3887,
        3899,
        3933,
        3943,
        3963,
        3966,
        3984,
        3988,
        3992,
        3995,
        4073,
        4079,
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
