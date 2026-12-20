"""Independent oracles for the remaining China-only problems without a matched reference."""

from collections import Counter, defaultdict, deque
from copy import deepcopy
from functools import cache
from heapq import heappop, heappush
from itertools import combinations, permutations, product
from pathlib import Path
import random
import sys
import unittest

from local_batch import Batch
from test_hot100 import TreeNode, nodes, tree

BATCH = Batch("special", dict(TreeNode=TreeNode))
M4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def circle(toys, circles, r):
    return sum(
        radius <= r
        and any((i - x) ** 2 + (j - y) ** 2 <= (r - radius) ** 2 for i, j in circles)
        for x, y, radius in toys
    )


def traffic(lanes):
    # Independent geometry in the plane. The entry is on the right-hand driving lane.
    directions = "ESWN"
    points = [(2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2), (1, 2)]

    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def bad(pair1, pair2):
        a, b = pair1
        c, d = pair2
        return b == d or (
            turn(a, b, c) * turn(a, b, d) < 0 and turn(c, d, a) * turn(c, d, b) < 0
        )

    goal = tuple(map(len, lanes))
    queue = deque([((0, 0, 0, 0), 0)])
    visited = set()
    while queue:
        state, steps = queue.popleft()
        if state == goal:
            return steps
        if state in visited:
            continue
        visited.add(state)
        available = [i for i in range(4) if state[i] < goal[i]]
        for size in range(1, len(available) + 1):
            for take in combinations(available, size):
                lines = [
                    (
                        points[2 * i],
                        points[2 * directions.index(lanes[i][state[i]]) + 1],
                    )
                    for i in take
                ]
                if not any(bad(a, b) for a, b in combinations(lines, 2)):
                    queue.append(
                        (tuple(v + (i in take) for i, v in enumerate(state)), steps + 1)
                    )


def bike(pos, terrain, obstacle):
    states = {(pos[0], pos[1], 1)}
    queue = deque(states)
    while queue:
        x, y, speed = queue.popleft()
        for a, b in M4:
            i, j = x + a, y + b
            if 0 <= i < len(terrain) and 0 <= j < len(terrain[0]):
                v = speed + terrain[x][y] - terrain[i][j] - obstacle[i][j]
                if v > 0 and (i, j, v) not in states:
                    states.add((i, j, v))
                    queue.append((i, j, v))
    return sorted([x, y] for x, y, v in states if v == 1 and [x, y] != pos)


def simulate(initial, edges, plans):
    values = initial.copy()
    for op, i in plans:
        if op == 1:
            assert values[i] % 2 == 0
            values[i] //= 2
        else:
            for a, b in edges:
                if i in (a, b):
                    values[a + b - i] += values[i] * (1 if op == 2 else -1)
            assert min(values) >= 0
    return values


def rooms(capacities, k):
    result = 0
    for kinds in product((0, -1), repeat=len(capacities)):
        line = list(range(sum(capacities) + 1))
        for cap, take in zip(capacities, kinds):
            output = []
            buffer = []
            for v in line:
                if len(buffer) == cap:
                    output.append(buffer.pop(take))
                buffer.append(v)
            line = output
        result += line == [k]
    return result


def boardlines(positions):
    lines = set()
    for x, y in positions:
        for dx, dy in ((1, 0), (0, 1), (1, -1), (1, 1)):
            for i in range(5):
                lines.add(
                    frozenset((x + (j - i) * dx, y + (j - i) * dy) for j in range(5))
                )
    return lines


def five(pieces):
    black = {(x, y) for x, y, c in pieces if not c}
    white = {(x, y) for x, y, c in pieces if c}
    lines = boardlines(white | black)
    assert not any(line <= black or line <= white for line in lines)
    bl = [line for line in lines if not line & white and len(line & black) >= 3]
    wh = [line for line in lines if not line & black and len(line & white) >= 4]
    # Any first move outside this set can be represented by a single distant point.
    candidates = set().union(*bl, *wh) - (black | white)
    if any(len(line - black) == 1 for line in bl):
        return "Black"
    draw = False
    for pos in candidates | {(10**12, 10**12)}:
        rivals = [line - white for line in wh if pos not in line]
        if rivals:
            continue
        draw = True
        remaining = [line - (black | {pos}) for line in bl]
        finishes = [next(iter(x)) for x in remaining if len(x) == 1]
        if finishes and not any(all(u == v for v in finishes) for u in finishes):
            return "Black"
    return "None" if draw else "White"


def rings(challenge):
    n = len(challenge)
    full = (1 << n) - 1
    for initial in range(max(challenge) + 1):

        @cache
        def walk(mask, score):
            if mask == full:
                return True
            for i, x in enumerate(challenge):
                if score < x or mask >> i & 1:
                    continue
                if not mask or (mask >> ((i - 1) % n) & 1 or mask >> ((i + 1) % n) & 1):
                    if walk(mask | 1 << i, score | x):
                        return True
            return False

        if walk(0, initial):
            return initial


def shields(times, positions):
    first, last = min(positions), max(positions)

    @cache
    def covers(k):
        if k > last:
            return [frozenset()]
        ways = covers(k + 1).copy()
        for end in (k, k + 1):
            if end <= last:
                ways.extend(x | {(k, end)} for x in covers(end + 1))
        return ways

    # Limit static masks to useful neighboring double shields for sparse public inputs.
    dp = {frozenset(): 0}
    for t in range(1, max(times) + 1):
        hit = {x for hour, x in zip(times, positions) if hour == t}
        nxt = {}
        for masks in covers(first):
            if hit - set().union(*masks):
                continue
            nxt[masks] = min(
                cost + len(masks) + sum(1 + (x != y) for x, y in masks - old)
                for old, cost in dp.items()
            )
        dp = nxt
    return min(dp.values())


def reclaim(prices, edges):
    graph = [0] * len(prices)
    for x, y in edges:
        graph[x] |= 1 << y
        graph[y] |= 1 << x
    full = (1 << len(prices)) - 1

    @cache
    def connected(mask):
        if not mask:
            return True
        todo = mask & -mask
        visited = 0
        while todo:
            bit = todo & -todo
            visited |= bit
            todo = (todo | graph[bit.bit_length() - 1]) & mask & ~visited
        return visited == mask

    @cache
    def rec(mask, paid):
        if not mask:
            return 0
        result = float("inf")
        for i, v in enumerate(prices):
            if mask >> i & 1 and connected(mask ^ (1 << i)):
                if paid:
                    result = min(result, v + rec(mask ^ (1 << i), True))
                if graph[i] & ~mask:
                    result = min(result, rec(mask ^ (1 << i), False))
        return result

    return rec(full, True)


def moles(items):
    dp = {(1, 1): 0}
    events = set(map(tuple, items))
    for sec in range(max(e[0] for e in items) + 1):
        if sec:
            dp = {
                (x, y): max(
                    (v for (a, b), v in dp.items() if abs(x - a) + abs(y - b) <= 1),
                    default=-(10**6),
                )
                for x in range(3)
                for y in range(3)
            }
        for p in dp:
            if (sec, *p) in events:
                dp[p] += 1
    return max(dp.values())


def cube_puzzle(shapes):
    n = len(shapes[0])
    shell = frozenset(p for p in product(range(n), repeat=3) if 0 in p or n - 1 in p)
    if sum("".join(s).count("1") for s in shapes) != len(shell):
        return False
    options = []
    for shape in shapes:
        choices = set()
        for axis in range(3):
            for side in [0, n - 1]:
                for flip_x, flip_y, diag in product([0, 1], repeat=3):
                    voxels = []
                    for i, row in enumerate(shape):
                        for j, c in enumerate(row):
                            if c == "0":
                                continue
                            p = [n - 1 - i if flip_x else i, n - 1 - j if flip_y else j]
                            if diag:
                                p.reverse()
                            p.insert(axis, side)
                            voxels.append(tuple(p))
                    choices.add(frozenset(voxels))
        options.append(choices)
    # Exact cover by a most constrained uncovered surface voxel.
    rev = defaultdict(list)
    for i, choices in enumerate(options):
        for cells in choices:
            for cell in cells:
                rev[cell].append((i, cells))

    @cache
    def fill(left, unused):
        if not left:
            return not unused
        chosen = None
        for cell in left:
            candidates = [
                (i, cells) for i, cells in rev[cell] if i in unused and cells <= left
            ]
            if not candidates:
                return False
            if chosen is None or len(candidates) < len(chosen):
                chosen = candidates
                if len(chosen) == 1:
                    break
        return any(fill(left - cells, unused - {i}) for i, cells in chosen)

    chosen = next(iter(options[0]))
    return fill(shell - chosen, frozenset(range(1, 6)))


def bridge(length, wood):
    dp = {(1, length): 0}
    for start, end in wood:
        nxt = {}
        for x in range(1, length + 1 - (end - start)):
            y = x + end - start
            nxt[x, y] = abs(x - start) + min(
                (v for (a, b), v in dp.items() if x <= b and a <= y), default=10**9
            )
        dp = nxt
    return min(dp.values())


def levels(root):
    def best(skip):
        vals = Counter()

        def visit(node, d):
            if not node:
                return
            if node == skip:
                visit(node.left or node.right, d)
            else:
                vals[d] += node.val
                visit(node.left, d + 1)
                visit(node.right, d + 1)

        visit(root, 0)
        return max(vals.values())

    return max(
        [best(None)] + [best(nd) for nd in nodes(root) if not (nd.left and nd.right)]
    )


def humid(seq):
    best = sum(seq)
    for signs in product([-1, 1], repeat=len(seq)):
        nums = [x * k for x, k in zip(seq, signs)]
        best = min(
            best,
            max(abs(sum(nums[a:b])) for a, b in combinations(range(len(seq) + 1), 2)),
        )
    return best


def letters(words):
    want = Counter("helloleetcode")
    if want - Counter("".join(words)):
        return -1

    @cache
    def rec(remaining, need):
        if not need:
            return 0
        best = 10**9
        for i, word in enumerate(remaining):
            for j, ch in enumerate(word):
                if ch not in need:
                    continue
                after = remaining[:i] + (word[:j] + word[j + 1 :],) + remaining[i + 1 :]
                best = min(
                    best, j * (len(word) - 1 - j) + rec(after, need.replace(ch, "", 1))
                )
                if best == 0:
                    return 0
        return best

    result = rec(tuple(words), "helloleetcode")
    rec.cache_clear()
    return result


def water(shape):
    # Four independent triangles (up, right, down, left) per cell.
    h, w = len(shape), len(shape[0])
    edges = defaultdict(set)

    def join(a, b):
        edges[a].add(b)
        edges[b].add(a)

    for r, row in enumerate(shape):
        for c, ch in enumerate(row):
            for i, (dr, dc) in enumerate([(-1, 0), (0, 1), (1, 0), (0, -1)]):
                p = (r, c, i)
                if 0 <= r + dr < h and 0 <= c + dc < w:
                    join(p, (r + dr, c + dc, (i + 2) % 4))
                else:
                    join(p, ("out",))
                if ch == "." or (ch == "l") == (i % 2 == 0):
                    join(p, (r, c, (i + 1) % 4))
    exterior = ("out",)
    # Water drains through the lowest possible spill point. A full-height
    # sealed chamber has no connection even when all edges are available.
    cost = {exterior: -1}
    heap = [(-1, exterior)]
    while heap:
        value, p = heappop(heap)
        if value != cost[p]:
            continue
        for q in edges[p]:
            if q == exterior:
                continue
            r, c, i = q
            spill = h - r - 1
            if p == exterior and i == 0:
                spill += 1
            if p != exterior:
                spill = max(spill, h - p[0] - 1)
            new = max(value, spill)
            if cost.get(q, h + 1) > new:
                cost[q] = new
                heappush(heap, (new, q))
    return sum(v >= h - p[0] for p, v in cost.items() if p != exterior) // 2


def camp(records):
    first = {}
    for i, path in enumerate(records):
        if path:
            for name in path.split("->"):
                first.setdefault(name, i)
    counts = Counter(i for i in first.values() if i)
    return max(counts, key=lambda i: (counts[i], -i), default=-1)


def blessing(fields):
    rects = [(2 * x - r, 2 * x + r, 2 * y - r, 2 * y + r) for x, y, r in fields]
    return max(
        sum(a <= x <= b and c <= y <= d for a, b, c, d in rects)
        for x, _, _, _ in rects
        for _, _, y, _ in rects
    )


def mirror(maze):
    n = len(maze)
    allowed = {(x, y) for x in range(n) for y in range(n) if maze[x][y] != "#"}
    start, goal = (next((x, y) for x, y in allowed if maze[x][y] == ch) for ch in "ST")

    def distances(unblocked):
        todo = deque([goal])
        result = {goal: 0}
        while todo:
            x, y = todo.popleft()
            for a, b in M4:
                p = x + a, y + b
                if p in unblocked and p not in result:
                    result[p] = result[x, y] + 1
                    todo.append(p)
        return result

    d = distances(allowed)
    for cap in range(n * n + 1):
        safe = {start, goal}
        for x, y in allowed:
            if all(
                p not in allowed or d.get(p, 10**9) <= cap
                for p in [(x, n - 1 - y), (n - 1 - x, y)]
            ):
                safe.add((x, y))
        if start in distances(safe):
            return cap
    return -1


def schemes(h, w, board):
    cells = list("".join(board))
    indices = [i for i, x in enumerate(cells) if x == "?"]

    def good(line):
        colored = "".join(line).replace(".", "")
        return all(a == b for a, b in zip(colored, colored[2:]))

    count = 0
    for fill in product(".BR", repeat=len(indices)):
        for i, x in zip(indices, fill):
            cells[i] = x
        if all(good(cells[p : p + w]) for p in range(0, h * w, w)) and all(
            good(cells[j::w]) for j in range(w)
        ):
            count += 1
    return count


def nand(k, values, ops):
    mask = (1 << k) - 1
    total = 0
    for op, x, y in ops:
        if op:
            for _ in range(x):
                for v in values:
                    y = ~(y & v) & mask
            total ^= y
        else:
            values[x] = y
    return total


def assemble(gems, p, target):
    @cache
    def arrange(values):
        if len(values) == 1:
            return ("1" + str(values[0]) + "9",)
        return tuple(
            "1" + a + b + "9"
            for i in range(1, len(values))
            for a in arrange(values[:i])
            for b in arrange(values[i:])
        )

    output = sum(
        int(s) % p == target for order in permutations(gems) for s in arrange(order)
    )
    arrange.cache_clear()
    return output


def check(t, n, fn, args, expected, public):
    k = int(n[4:])
    if k == 46:
        final, total, edges, plans = args
        origin = fn(*args)
        t.assertEqual(sum(origin), total)
        t.assertTrue(min(origin) >= 0)
        t.assertEqual(simulate(origin, edges, plans)[1:], final)
        if public:
            t.assertEqual(origin, [5, 7, 9])
        return
    if k == 60:
        args = [tree(args[0])]
    solve = {
        42: circle,
        43: traffic,
        45: bike,
        47: rooms,
        48: five,
        49: rings,
        53: shields,
        54: reclaim,
        57: moles,
        58: cube_puzzle,
        59: bridge,
        60: levels,
        65: humid,
        69: letters,
        71: water,
        73: camp,
        74: blessing,
        75: mirror,
        76: schemes,
        81: nand,
        82: assemble,
    }[k]
    want = solve(*deepcopy(args))
    if expected is not None:
        t.assertEqual(want, expected)
    got = fn(*deepcopy(args))
    t.assertEqual(got, want, msg=str(args)[:400])
    if k == 58:
        t.assertIs(got, want)


def puzzle(rng, size):
    # Assemble a guaranteed exact cover first. Every face interior is filled.
    n = size
    pieces = [[["0"] * n for i in range(n)] for j in range(6)]
    for p in product(range(n), repeat=3):
        sides = [i for i, v in enumerate(p) if v in (0, n - 1)]
        if sides:
            axis = rng.choice(sides)
            x, y = [v for i, v in enumerate(p) if i != axis]
            pieces[2 * axis + (p[axis] > 0)][x][y] = "1"
    rng.shuffle(pieces)
    return [["".join(line) for line in shape] for shape in pieces]


def generate(n):
    k = int(n[4:])
    rng = random.Random(n)
    ri = rng.randint
    if k == 43:
        for lines in product(*[["", *set("ESWN").difference(c)] for c in "ESWN"]):
            yield [list(lines)]
    if k == 49:
        for values in product(range(1, 6), repeat=4):
            yield [list(values)]
        yield [[1, 1, 1]]
    if k == 48:
        for color in range(2):
            for size in range(3, 5):
                for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    for use in combinations(range(5), size):
                        yield [[[p * dx, p * dy, color] for p in use]]
    if k == 54:
        for size in range(2, 6):
            pairs = list(combinations(range(size), 2))
            for bits in range(1 << len(pairs)):
                edges = [e for i, e in enumerate(pairs) if bits >> i & 1]
                seen = {0}
                for _ in range(size):
                    for u, v in edges:
                        if u in seen or v in seen:
                            seen.update([u, v])
                if len(seen) == size:
                    yield [[ri(1, 99) for _ in range(size)], list(map(list, edges))]
    if k == 71:
        for data in product(".lr", repeat=6):
            yield [["".join(data[:3]), "".join(data[3:])]]
    if k == 57:
        yield [[[0, 1, 0], [0, 0, 1]]]
    if k == 65:
        yield [[20, 10]]
    if k == 82:
        for p in (2, 3, 5, 7, 11, 19, 97):
            for x in range(min(6, p)):
                yield [[0, 0, 21, 9, 123], p, x]
    for _ in range({43: 55, 58: 45, 69: 24, 82: 80}.get(k, 120)):
        if k == 42:
            positions = rng.sample(list(product(range(12), repeat=2)), ri(1, 16))
            yield [
                [[a, b, ri(1, 10)] for a, b in positions],
                [[ri(0, 12), ri(0, 12)] for j in range(ri(1, 16))],
                ri(1, 10),
            ]
        elif k == 43:
            yield [
                [
                    "".join(rng.choices("ESWN".replace(c, ""), k=ri(0, 3)))
                    for c in "ESWN"
                ]
            ]
        elif k == 45:
            h, w = ri(1, 5), ri(1, 5)
            yield [
                [ri(0, h - 1), ri(0, w - 1)],
                [[ri(0, 8) for j in range(w)] for _ in range(h)],
                [[ri(0, 4) for j in range(w)] for _ in range(h)],
            ]
        elif k == 46:
            # Only generate instances whose final zero count has a unique inverse.
            size = ri(2, 9)
            edges = [[i, ri(0, i - 1)] for i in range(1, size)]
            plans = []
            initial = [ri(1, 12) * 64 for i in range(size)]
            for i in range(ri(1, 7)):
                op = ri(1, 3)
                u = ri(0, size - 1)
                try:
                    simulate(initial, edges, plans + [[op, u]])
                except AssertionError:
                    continue
                plans.append([op, u])
            if not plans:
                plans = [[1, 0]]

            def restore(x):
                counts = [x] + final[1:]
                for op, u in reversed(plans):
                    if op == 1:
                        counts[u] *= 2
                    else:
                        for a, b in edges:
                            if u in (a, b):
                                counts[a + b - u] += counts[u] * (-1 if op == 2 else 1)
                return sum(counts)

            final = simulate(initial, edges, plans)
            if restore(0) == restore(1):
                continue
            yield [final[1:], sum(initial), edges, plans]
        elif k == 47:
            caps = [ri(1, 7) for i in range(ri(1, 8))]
            yield [caps, ri(0, sum(caps))]
        elif k == 48:
            pos = rng.sample(list(product(range(7), repeat=2)), ri(0, 24))
            pieces = [[x, y, ri(0, 1)] for x, y in pos]
            try:
                five(pieces)
            except AssertionError:
                continue
            yield [pieces]
        elif k == 49:
            yield [[ri(1, 25) for j in range(ri(1, 9))]]
        elif k == 53:
            data = rng.sample(list(product(range(1, 5), range(4))), ri(1, 12))
            yield [[i for i, j in data], [j for i, j in data]]
        elif k == 54:
            size = ri(2, 9)
            edges = {(ri(0, i - 1), i) for i in range(1, size)}
            edges.update(e for e in combinations(range(size), 2) if rng.random() < 0.3)
            yield [[ri(1, 100) for i in range(size)], list(map(list, edges))]
        elif k == 57:
            yield [
                list(
                    map(
                        list,
                        rng.sample(
                            list(product(range(12), range(3), range(3))), ri(1, 23)
                        ),
                    )
                )
            ]
        elif k == 58:
            shapes = puzzle(rng, ri(3, 4))
            if ri(0, 1):
                i = ri(0, 5)
                shapes[i][0] = shapes[i][0].translate(str.maketrans("01", "10"))
            yield [shapes]
        elif k == 59:
            length = ri(1, 13)
            yield [
                length,
                [sorted([ri(1, length), ri(1, length)]) for _ in range(ri(1, 9))],
            ]
        elif k == 60:
            size = ri(2, 35)
            result = [ri(-15, 8)]
            slots = 2
            rest = size - 1
            while rest:
                if slots == 1 or rng.random() < 0.5:
                    result.append(ri(-15, 8))
                    slots += 1
                    rest -= 1
                else:
                    result.append(None)
                    slots -= 1
            yield [result]
        elif k == 65:
            yield [[ri(1, 15) for _ in range(ri(1, 9))]]
        elif k == 69:
            letters_ = list("helloleetcode")
            rng.shuffle(letters_)
            if ri(0, 4) == 0:
                letters_[0] = "s"
            words = ["".join(letters_[i : i + 4]) for i in range(0, len(letters_), 4)]
            for i in range(len(words)):
                words[i] = "x" + words[i] + "z"
            yield [words]
        elif k == 71:
            w = ri(1, 7)
            yield [["".join(rng.choices(".lr", k=w)) for j in range(ri(1, 7))]]
        elif k == 73:
            yield [
                [
                    "->".join(
                        rng.choices(
                            ["xa", "Bee", "bee", "ac", "y", "ABC", "a"], k=ri(0, 10)
                        )
                    )
                    for j in range(ri(1, 10))
                ]
            ]
        elif k == 74:
            yield [[[ri(0, 10), ri(0, 10), ri(1, 12)] for j in range(ri(1, 12))]]
        elif k == 75:
            size = ri(4, 7)
            maze = rng.choices("...#", k=size * size)
            a, b = rng.sample(range(size * size), 2)
            maze[a] = "S"
            maze[b] = "T"
            yield [["".join(maze[i : i + size]) for i in range(0, len(maze), size)]]
        elif k == 76:
            h, w = ri(1, 4), ri(1, 4)
            yield [h, w, ["".join(rng.choices(".RB?", k=w)) for i in range(h)]]
        elif k == 81:
            bits = ri(1, 20)
            size = ri(1, 14)

            def number():
                return rng.randrange(1 << bits)

            ops = [
                [1, ri(1, 14), number()] if ri(0, 1) else [0, ri(0, size - 1), number()]
                for _ in range(ri(1, 25))
            ]
            ops.append([1, ri(1, 15), number()])
            yield [bits, [number() for j in range(size)], ops]
        elif k == 82:
            p = rng.choice([2, 3, 5, 7, 11, 29, 37, 67, 73, 193])
            yield [[ri(0, ri(1, 185)) for i in range(ri(1, 6))], p, ri(0, p - 1)]
        else:
            raise ValueError(n)


class RemainingTests(unittest.TestCase):
    pass


required = {
    f"LCP {n:02}"
    for n in (
        42,
        43,
        45,
        46,
        47,
        48,
        49,
        53,
        54,
        57,
        58,
        59,
        60,
        65,
        69,
        71,
        73,
        74,
        75,
        76,
        81,
        82,
    )
}
for key in sorted(required):
    setattr(
        RemainingTests,
        "test_" + key.replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )

if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
