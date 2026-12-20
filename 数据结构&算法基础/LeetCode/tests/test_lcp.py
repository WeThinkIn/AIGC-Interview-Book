"""Compare CN-specific problems with exhaustive small-instance solvers."""

from collections import deque
from functools import cache
from itertools import combinations, permutations, product
from heapq import heappop, heappush
from math import gcd, isclose
from pathlib import Path
import random
import sys
import unittest

from local_batch import Batch
from test_hot100 import TreeNode, tree, nodes

BATCH = Batch("lcp", dict(TreeNode=TreeNode))


def steps(h, w, p):
    r, c = divmod(p, w)
    for i, j in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
        if 0 <= i < h and 0 <= j < w:
            yield i * w + j


def domino(h, w, broken):
    @cache
    def place(free):
        if not free:
            return 0
        i = min(free)
        left = free - {i}
        return max(
            [place(left)] + [1 + place(left - {j}) for j in steps(h, w, i) if j in left]
        )

    return place(frozenset(range(h * w)) - {r * w + c for r, c in broken})


def stones(board):
    h, w = len(board), len(board[0])
    layout = "".join(board)
    gates = {
        i: 1 << j for j, i in enumerate(i for i, k in enumerate(layout) if k == "M")
    }
    start = layout.index("S")
    todo = deque([(start, 0, False, 0)])
    seen = set()
    while todo:
        p, mask, load, d = todo.popleft()
        if (p, mask, load) in seen:
            continue
        seen.add((p, mask, load))
        if layout[p] == "T" and mask.bit_count() == len(gates):
            return d
        if not load and layout[p] == "O":
            todo.appendleft((p, mask, True, d))
        if load and p in gates:
            todo.appendleft((p, mask | gates[p], False, d))
        for q in steps(h, w, p):
            if layout[q] != "#":
                todo.append((q, mask, load, d + 1))
    return -1


def split(numbers):
    dp = [0]
    for end, x in enumerate(numbers):
        dp.append(1 + min(dp[i] for i in range(end + 1) if gcd(x, numbers[i]) > 1))
    return dp[-1]


def turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def triangles(edges, values):
    edges = set(map(frozenset, edges))
    triples = [
        set(t)
        for t in combinations(range(len(values)), 3)
        if all(frozenset(e) in edges for e in combinations(t, 2))
    ]
    return max(
        (sum(values[i] for i in x | y) for x in triples for y in triples if x & y),
        default=0,
    )


def bus(target, inc, dec, jumps, cost):
    todo = [(0, 0)]
    visited = set()
    while todo:
        t, x = heappop(todo)
        if x == target:
            return t % 1000000007
        if x in visited:
            continue
        visited.add(x)
        if x:
            heappush(todo, (t + dec, x - 1))
        if x < target:
            heappush(todo, (t + inc, x + 1))
            for k, fee in zip(jumps, cost):
                heappush(todo, (t + fee, x * k))


@cache
def pursuit(edges):
    # Fixed point for all possible adversarial replies, including staying still.
    n = len(edges)
    near = {i: {i} for i in range(1, n + 1)}
    for u, v in edges:
        near[u].add(v)
        near[v].add(u)
    won = {(i, i): 0 for i in near}
    round_id = 0
    while True:
        round_id += 1
        new = {
            (a, b): round_id
            for a in near
            for b in near
            if (a, b) not in won
            if any(i == b or all((i, j) in won for j in near[b]) for i in near[a])
        }
        if not new:
            return won
        won.update(new)


@cache
def tricks(n):
    answers = set()
    for k in range(1, n + 1):
        left = list(range(1, n + 1))
        result = []
        while left:
            left = left[1::2] + left[::2]
            result.extend(left[:k])
            left = left[k:]
        answers.add(tuple(result))
    return answers


def landmarks(root):
    items = nodes(root)
    count = len(items)
    d = [[0 if i == j else count for i in range(count)] for j in range(count)]
    for i, node in enumerate(items):
        for child in (node.left, node.right):
            if child is not None:
                j = items.index(child)
                d[i][j] = d[j][i] = 1
    for k in range(count):
        for i in range(count):
            for j in range(count):
                d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    for size in range(count + 1):
        for selected in combinations(range(count), size):
            if len({tuple(row[v] for v in selected) for row in d}) == count:
                return size


def box(t, cls, names, params):
    h, w = params[0]
    coords = (
        [(i, h) for i in range(w)]
        + [(w, h - i) for i in range(h)]
        + [(w - i, 0) for i in range(w)]
        + [(0, i) for i in range(h)]
    )
    indices = {xy: i for i, xy in enumerate(coords)}
    active = set()
    actual = cls(h, w)
    results = [None]
    for name, args in zip(names[1:], params[1:], strict=True):
        i = args[0]
        if name == "close":
            active.remove(i)
            t.assertIsNone(actual.close(i))
            results.append(None)
            continue
        active.add(i)
        x, y = coords[i]
        direction = args[1]
        dx, dy = next(
            (u, u * direction)
            for u in [1, -1]
            if 0 <= x + u <= w and 0 <= y + u * direction <= h
        )
        for _ in range(8 * h * w + 1):
            x += dx
            y += dy
            if (x, y) in indices and indices[x, y] in active:
                break
            if x in (0, w):
                dx = -dx
            if y in (0, h):
                dy = -dy
        else:
            t.fail("No optical exit")
        results.append(indices[x, y])
        t.assertEqual(actual.open(*args), results[-1])
    return results


def escape(frames):
    h, w = len(frames[0]), len(frames[0][0])
    states = {(0, None, False)}
    for level in frames[1:]:
        mask = "".join(level)
        nxt = set()
        for old, permanent, temp in states:
            for p in [old, *steps(h, w, old)]:
                if mask[p] == "." or p == permanent:
                    nxt.add((p, permanent, temp))
                else:
                    if permanent is None:
                        nxt.add((p, p, temp))
                    if not temp:
                        nxt.add((p, permanent, True))
        states = nxt
    return any(p == h * w - 1 for p, _, _ in states)


def tasks(todo):
    usable = sorted({d for a, b, c in todo for d in range(a, b + 1)})
    for k in range(len(usable) + 1):
        if any(
            all(sum(a <= v <= b for v in sel) >= need for a, b, need in todo)
            for sel in combinations(usable, k)
        ):
            return k


def charge_time(paths, cap, start, end, charge):
    inf = 10**12
    best = [[inf] * (cap + 1) for _ in charge]
    best[start][0] = 0
    # Buy any affordable number of units at once and traverse one edge.
    for _ in range(len(charge) * (cap + 1)):
        old = [row.copy() for row in best]
        for u, v, dist in paths:
            for x, y in ((u, v), (v, u)):
                for fuel, time in enumerate(old[x]):
                    if time == inf:
                        continue
                    for leave in range(max(dist, fuel), cap + 1):
                        cost = time + dist + (leave - fuel) * charge[x]
                        best[y][leave - dist] = min(best[y][leave - dist], cost)
        if old == best:
            break
    return min(best[end]) if min(best[end]) < inf else -1


def groups(tiles):
    @cache
    def rec(remaining):
        if len(remaining) < 3:
            return 0
        x = remaining[0]
        ans = rec(remaining[1:])
        for take in ((x, x, x), (x, x + 1, x + 2)):
            left = list(remaining)
            for v in take:
                if v not in left:
                    break
                left.remove(v)
            else:
                ans = max(ans, 1 + rec(tuple(left)))
        return ans

    return rec(tuple(sorted(tiles)))


def area(lines):
    pts = [
        ((b - d) / (c - a), (b * c - a * d) / (c - a))
        for (a, b), (c, d) in combinations(lines, 2)
        if a != c
    ]
    if not pts:
        return 0
    xs, ys = zip(*pts)
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def castle(board):
    w = len(board[0])
    s = "".join(board)
    grass = [i for i, x in enumerate(s) if x == "."]
    portals = {i for i, x in enumerate(s) if x == "P"}
    for k in range(len(grass) + 1):
        for cover in combinations(grass, k):
            blocked = set(cover) | {i for i, x in enumerate(s) if x == "#"}
            reach = {s.index("C")}
            stack = list(reach)
            while stack:
                p = stack.pop()
                if s[p] == "S":
                    break
                candidates = set(steps(2, w, p))
                if s[p] == "P":
                    candidates.update(portals)
                for u in candidates - blocked - reach:
                    reach.add(u)
                    stack.append(u)
            else:
                return k
    return -1


def check(t, n, fn, args, expected, public):
    num = int(n[4:])
    if num == 15:
        points, dirs = args
        for indices in (fn(*args), expected):
            if indices is not None:
                t.assertEqual(sorted(indices), list(range(len(points))))
                for i, d in enumerate(dirs):
                    t.assertGreater(
                        (1 if d == "L" else -1)
                        * turn(*(points[j] for j in indices[i : i + 3])),
                        0,
                    )
        return
    if num == 27:
        actual = box(t, fn, *args)
        if public:
            t.assertEqual(actual, expected)
        return
    if num == 21:
        edges, a, b = args
        want = pursuit(tuple(map(tuple, edges))).get((a, b), -1)
    elif num == 23:
        want = tuple(args[0]) in tricks(len(args[0]))
    elif num == 26:
        args = [tree(args[0])]
        want = landmarks(*args)
    else:
        want = {
            4: domino,
            13: stones,
            14: split,
            16: triangles,
            20: bus,
            31: escape,
            32: tasks,
            35: charge_time,
            36: groups,
            37: area,
            38: castle,
        }[num](*args)
    if expected is not None:
        t.assertEqual(want, expected)
    actual = fn(*args)
    if num == 37:
        t.assertTrue(isclose(actual, want, abs_tol=1e-7, rel_tol=1e-8))
    elif num in (23, 31):
        t.assertIs(actual, want)
    else:
        t.assertEqual(actual, want)


def generate(n):
    num = int(n[4:])
    rng = random.Random(n)
    rand = rng.randint
    if num == 21:
        for size in (3, 4, 5):
            ids = list(range(1, size + 1))
            for edges in combinations(combinations(ids, 2), size):
                reached = {1}
                for _ in ids:
                    for u, v in edges:
                        if u in reached or v in reached:
                            reached.update((u, v))
                if len(reached) < size:
                    continue
                for a, b in permutations(ids, 2):
                    yield [list(map(list, edges)), a, b]
    if num == 23:
        for i in range(1, 8):
            for perm in permutations(range(1, i + 1)):
                yield [list(perm)]
    if num == 31:
        for bits in product(".#", repeat=10):
            yield [
                [["...", "..."]]
                + [
                    ["." + "".join(bits[k : k + 2]), "".join(bits[k + 2 : k + 4]) + "."]
                    for k in (0, 4)
                ]
                + [["." + bits[8] + "#", "#" + bits[9] + "."]]
            ]
    if num == 4:
        for mask in range(512):
            yield [3, 3, [list(divmod(i, 3)) for i in range(9) if mask >> i & 1]]
    if num == 16:
        for mask in range(1, 1024):
            yield [
                [
                    list(edge)
                    for i, edge in enumerate(combinations(range(5), 2))
                    if mask >> i & 1
                ],
                [1, 4, 2, 3, 5],
            ]
    if num == 32:
        yield [[[0, 0, 1], [10**9 - 2, 10**9, 2]]]
    if num == 14:
        yield [[2, 3, 5, 7]]
    if num == 38:
        for s in product(".#PS", repeat=5):
            if "S" in s:
                yield [["C" + "".join(s[:2]), "".join(s[2:])]]
    for _ in range(240):
        if num == 4:
            h, w = rand(1, 4), rand(1, 5)
            yield [
                h,
                w,
                [[r, c] for r in range(h) for c in range(w) if rng.random() < 0.4],
            ]
        elif num == 13:
            h, w = rand(2, 4), rand(2, 5)
            cells = rng.choices(".#O", k=h * w)
            pos = rng.sample(range(h * w), rand(2, min(6, h * w)))
            for i, v in zip(pos, "STMMMM"):
                cells[i] = v
            yield [["".join(cells[i : i + w]) for i in range(0, h * w, w)]]
        elif num == 14:
            yield [[rand(2, 200) for i in range(rand(1, 20))]]
        elif num == 15:
            size = rand(3, 15)
            points = []
            while len(points) < size:
                p = [rand(0, 100), rand(0, 100)]
                if p not in points and all(
                    turn(a, b, p) for a, b in combinations(points, 2)
                ):
                    points.append(p)
            yield [points, "".join(rng.choices("LR", k=size - 2))]
        elif num == 16:
            size = rand(3, 10)
            edges = [
                list(x) for x in combinations(range(size), 2) if rng.random() < 0.7
            ]
            yield [edges or [[0, 1]], [rand(0, 18) for _ in range(size)]]
        elif num == 20:
            jumps = rng.sample(range(2, 13), rand(1, 6))
            yield [
                rand(1, 110),
                rand(1, 14),
                rand(1, 15),
                jumps,
                [rand(1, 22) for j in jumps],
            ]
        elif num == 21:
            size = rand(6, 12)
            length = rand(3, size)
            edges = [[v, v % length + 1] for v in range(1, length + 1)]
            edges.extend([v, rand(1, v - 1)] for v in range(length + 1, size + 1))
            yield [edges, *rng.sample(range(1, size + 1), 2)]
        elif num == 23:
            size = rand(1, 80)
            target = list(rng.choice(sorted(tricks(size))))
            if rng.random() < 0.5:
                rng.shuffle(target)
            yield [target]
        elif num == 26:
            size = rand(2, 10)
            items = rng.sample(range(1, size + 1), size)
            order = [items.pop()]
            count = 2
            while items:
                if count == 1 or rng.random() < 0.68:
                    order.append(items.pop())
                    count += 1
                else:
                    order.append(None)
                    count -= 1
            yield [order]
        elif num == 27:
            h, w = rand(1, 10), rand(1, 10)
            opened = set()
            names = ["BlackBox"]
            params = [[h, w]]
            for i in range(80):
                if opened and rng.random() < 0.32:
                    p = rng.choice(sorted(opened))
                    opened.remove(p)
                    names.append("close")
                    params.append([p])
                else:
                    p = rng.randrange(2 * (h + w))
                    opened.add(p)
                    names.append("open")
                    params.append(
                        [
                            p,
                            {0: -1, w: 1, w + h: -1, w * 2 + h: 1}.get(
                                p, rng.choice([-1, 1])
                            ),
                        ]
                    )
            yield [names, params]
        elif num == 31:
            h, w = rand(1, 4), rand(1, 4)
            frames = []
            for _ in range(rand(1, 10)):
                s = rng.choices(".##", k=h * w)
                s[0] = s[-1] = "."
                frames.append(["".join(s[i : i + w]) for i in range(0, len(s), w)])
            yield [frames]
        elif num == 32:
            intervals = []
            for i in range(rand(2, 7)):
                a = rand(0, 8)
                b = rand(a, 9)
                intervals.append([a, b, rand(1, b - a + 1)])
            yield [intervals]
        elif num == 35:
            size = rand(2, 7)
            cap = rand(1, 7)
            paths = [[i, rand(0, i - 1), rand(1, cap)] for i in range(1, size)]
            paths.extend(
                [i, j, rand(1, 10)]
                for i, j in combinations(range(size), 2)
                if rng.random() < 0.38 and [j, i] not in [e[:2] for e in paths]
            )
            yield [
                paths,
                cap,
                *rng.sample(range(size), 2),
                [rand(1, 10) for i in range(size)],
            ]
        elif num == 36:
            yield [[rand(1, rand(2, 9)) for i in range(rand(1, 25))]]
        elif num == 37:
            lines = {(rand(1, 10), rand(-30, 30)) for _ in range(rand(1, 22))}
            yield [list(map(list, lines))]
        elif num == 38:
            w = rand(2, 6)
            chars = rng.choices("...#PS", k=2 * w)
            p, q = rng.sample(range(w * 2), 2)
            chars[p], chars[q] = "S", "C"
            yield [["".join(chars[:w]), "".join(chars[w:])]]
        else:
            raise ValueError(n)


class SpecialTests(unittest.TestCase):
    pass


required = {
    f"LCP {n:02}"
    for n in (4, 13, 14, 15, 16, 20, 21, 23, 26, 27, 31, 32, 35, 36, 37, 38)
}
for key in sorted(required):
    setattr(
        SpecialTests,
        "test_" + key.replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )

if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
