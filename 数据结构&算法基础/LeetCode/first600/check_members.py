"""Independent local checks for 104 premium algorithm tasks. No platform login or network."""

import argparse, json, random, re, runpy, itertools, collections, functools
from hashlib import sha256
from pathlib import Path

BASE = Path(__file__).resolve().parent
counts = collections.Counter()
rng = random.Random(600)


class Node:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right
        self.children = left if isinstance(left, list) else []
        self.next = left
        self.parent = None


T = Node


class Nested:
    def __init__(self, x):
        self.x = x

    def isInteger(self):
        return isinstance(self.x, int)

    def getInteger(self):
        return self.x

    def getList(self):
        return [Nested(x) for x in self.x]


@functools.cache
def source(n):
    return runpy.run_path(
        str(BASE / str(n) / "solution.py"),
        init_globals={"TreeNode": T, "ListNode": T, "Node": T, "NestedInteger": Nested},
    )


def sol(n, *args, cls="Solution"):
    return source(n)[cls](*args)


def eq(n, x, y):
    if x != y:
        raise AssertionError((n, repr(x)[:200], repr(y)[:200]))
    counts[n] += 1


def groups(seq):
    return sorted(sorted(x) for x in seq)


def strings(alphabet, maxlen):
    for k in range(maxlen + 1):
        for item in itertools.product(alphabet, repeat=k):
            yield "".join(item)


def plain(root):
    if root:
        return (root.val, plain(root.left), plain(root.right))


def seq(n):
    return [rng.randrange(-10, 11) for _ in range(n)]


def part_a():
    for root, expected in [
        (None, None),
        (T(1), (1, None, None)),
        (
            T(1, T(2, T(4), T(5)), T(3)),
            (4, (5, None, None), (2, (3, None, None), (1, None, None))),
        ),
    ]:
        eq(156, plain(sol(156).upsideDownBinaryTree(root)), expected)
    for n in (157, 158):
        for size in range(21):
            stream = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:size]
            for block in range(1, 11):
                reader = sol(n)
                pos = used = 0

                def read4(buf):
                    nonlocal pos
                    chunk = stream[pos : pos + 4]
                    buf[: len(chunk)] = chunk
                    pos += len(chunk)
                    return len(chunk)

                reader.read.__globals__["read4"] = read4
                for _ in range(1 if n == 157 else size // block + 3):
                    out = ["?"] * block
                    copied = reader.read(out, block)
                    want = stream[used : used + block]
                    eq(n, (copied, "".join(out[:copied])), (len(want), want))
                    used += copied
    for s in strings("abc", 7):
        for k in range(4):
            want = max(
                (
                    j - i
                    for i in range(len(s))
                    for j in range(i + 1, len(s) + 1)
                    if len(set(s[i:j])) <= k
                ),
                default=0,
            )
            eq(340, sol(340).lengthOfLongestSubstringKDistinct(s, k), want)
            if k == 2:
                eq(159, sol(159).lengthOfLongestSubstringTwoDistinct(s), want)
    for a in strings("ab", 5):
        variants = {a[:i] + a[i + 1 :] for i in range(len(a))}
        for i in range(len(a) + 1):
            for c in "ab":
                variants.add(a[:i] + c + a[i:])
                if i < len(a):
                    variants.add(a[:i] + c + a[i + 1 :])
        variants.discard(a)
        for b in strings("ab", 5):
            eq(161, sol(161).isOneEditDistance(a, b), b in variants)
    for mask in range(256):
        data = [i - 4 for i in range(8) if mask >> i & 1]
        out = sol(163).findMissingRanges(data, -4, 3)
        eq(
            163,
            [v for a, b in out for v in range(a, b + 1)],
            [v for v in range(-4, 4) if v not in data],
        )
        assert all(b + 1 < c for (_, b), (c, _) in zip(out, out[1:]))
    obj = sol(170, cls="TwoSum")
    seen = []
    for x in seq(50):
        obj.add(x)
        seen.append(x)
        sums = set(map(sum, itertools.combinations(seen, 2)))
        for t in range(-24, 25):
            eq(170, obj.find(t), t in sums)
    for s in ("a", "a bcd", "a bc d ef", "python java cpp"):
        buf = list(s)
        eq(186, sol(186).reverseWords(buf), None)
        eq(186, "".join(buf), " ".join(s.split()[::-1]))
    for _ in range(40):
        words = list("abcabc") + rng.choices(list("abc"), k=10)
        rng.shuffle(words)
        obj = sol(244, words, cls="WordDistance")
        for x in "abc":
            for y in "abc":
                want = min(
                    abs(i - j)
                    for i, c in enumerate(words)
                    if c == x
                    for j, d in enumerate(words)
                    if d == y and i != j
                )
                if x != y:
                    eq(243, sol(243).shortestDistance(words, x, y), want)
                    eq(244, obj.shortest(x, y), want)
                eq(245, sol(245).shortestWordDistance(words, x, y), want)
    rota = str.maketrans("01689", "01986")
    ok = []
    for i in range(10000):
        s = str(i)
        want = set(s) <= set("01689") and s == s[::-1].translate(rota)
        eq(246, sol(246).isStrobogrammatic(s), want)
        if want:
            ok.append(i)
    for n in range(1, 5):
        eq(
            247,
            sorted(sol(247).findStrobogrammatic(n)),
            [str(v) for v in ok if len(str(v)) == n],
        )
    for a, b in [(0, 0), (0, 9999)] + [
        sorted(rng.sample(range(10000), 2)) for _ in range(400)
    ]:
        eq(
            248,
            sol(248).strobogrammaticInRange(str(a), str(b)),
            sum(a <= v <= b for v in ok),
        )
    eq(
        248,
        sol(248).strobogrammaticInRange("0", "9" * 15),
        sum(
            3 if k == 1 else 4 * 5 ** (k // 2 - 1) * (1 if k % 2 == 0 else 3)
            for k in range(1, 16)
        ),
    )
    examples = ["abc", "bcd", "acef", "xyz", "az", "ba", "a", "z", "a"]
    eq(
        249,
        groups(sol(249).groupStrings(examples)),
        groups([["abc", "bcd", "xyz"], ["acef"], ["az", "ba"], ["a", "a", "z"]]),
    )
    eq(250, sol(250).countUnivalSubtrees(T(5, T(1, T(5), T(5)), T(5, None, T(5)))), 4)
    eq(250, sol(250).countUnivalSubtrees(None), 0)
    for _ in range(100):
        matrix = [seq(rng.randrange(6)) for _ in range(rng.randrange(10))]
        obj = sol(251, matrix, cls="Vector2D")
        for x in sum(matrix, []):
            eq(251, (obj.hasNext(), obj.hasNext(), obj.next()), (True, True, x))
        eq(251, obj.hasNext(), False)
    for _ in range(200):
        intervals = [sorted(rng.sample(range(10), 2)) for _ in range(rng.randrange(10))]
        need = max(sum(a <= t < b for a, b in intervals) for t in range(10))
        eq(252, sol(252).canAttendMeetings(intervals[:]), need <= 1)
        eq(253, sol(253).minMeetingRooms(intervals[:]), need)

    def factors(n, k):
        for i in range(k, n + 1):
            if n % i == 0:
                if n == i:
                    yield (i,)
                for tail in factors(n // i, i):
                    yield (i,) + tail

    for n in range(1, 130):
        eq(
            254,
            sorted(map(tuple, sol(254).getFactors(n))),
            sorted(a for a in factors(n, 2) if len(a) > 1),
        )

    def preorder(x):
        if not x:
            return True
        left = [k for k in x[1:] if k < x[0]]
        right = [k for k in x[1:] if k > x[0]]
        return list(x[1:]) == left + right and preorder(left) and preorder(right)

    for vals in itertools.permutations(range(7)):
        eq(255, sol(255).verifyPreorder(list(vals)), preorder(vals))
    for k in (2, 3, 4):
        for _ in range(60):
            count = rng.randrange(1, 6)
            a = [[rng.randint(1, 10) for _ in range(k)] for _ in range(count)]
            best = min(
                sum(x[j] for x, j in zip(a, cols))
                for cols in itertools.product(range(k), repeat=count)
                if all(x != y for x, y in zip(cols, cols[1:]))
            )
            if k == 3:
                eq(256, sol(256).minCost(a), best)
            eq(265, sol(265).minCostII(a), best)
    for _ in range(200):
        a = seq(rng.randrange(14))
        t = rng.randrange(-8, 9)
        eq(
            259,
            sol(259).threeSumSmaller(a[:], t),
            sum(sum(x) < t for x in itertools.combinations(a, 3)),
        )
    for n in range(1, 6):
        edges = list(itertools.combinations(range(n), 2))
        for mask in range(1 << len(edges)):
            selected = [list(e) for i, e in enumerate(edges) if mask >> i & 1]
            sets = [{i} for i in range(n)]
            for u, v in selected:
                a, b = [next(s for s in sets if x in s) for x in (u, v)]
                if a is not b:
                    sets.remove(b)
                    a.update(b)
            eq(
                261,
                sol(261).validTree(n, selected),
                len(sets) == 1 and len(selected) == n - 1,
            )
            eq(323, sol(323).countComponents(n, selected), len(sets))
    for s in strings("abc", 5):
        if not s:
            continue
        pal = {"".join(p) for p in itertools.permutations(s) if p == p[::-1]}
        eq(266, sol(266).canPermutePalindrome(s), bool(pal))
        eq(267, sorted(sol(267).generatePalindromes(s)), sorted(pal))
    for words, expected in [
        (["wrt", "wrf", "er", "ett", "rftt"], "wertf"),
        (["z", "x", "z"], ""),
        (["ab", "a"], ""),
        (["z", "x"], "zx"),
        (["a", "a"], "a"),
    ]:
        eq(269, sol(269).alienOrder(words), expected)


def make_tree(values, parent=None):
    if not values:
        return None
    i = len(values) // 2
    root = T(values[i])
    root.parent = parent
    root.left = make_tree(values[:i], root)
    root.right = make_tree(values[i + 1 :], root)
    return root


def inorder(root):
    if root:
        yield from inorder(root.left)
        yield root
        yield from inorder(root.right)


def part_b():
    for size in range(1, 36):
        values = sorted(rng.sample(range(-100, 150), size))
        root = make_tree(values)
        nodes = list(inorder(root))
        for k, node in enumerate(nodes):
            successor = nodes[k + 1] if k + 1 < size else None
            eq(285, sol(285).inorderSuccessor(root, node), successor)
            eq(510, sol(510).inorderSuccessor(node), successor)
        for target in (-100.2, 124.2, 0.5, 3, 14.9):
            best = sorted(values, key=lambda v: (abs(v - target), v))
            eq(270, sol(270).closestValue(root, target), best[0])
            for k in (1, size, (size + 1) // 2):
                eq(
                    272,
                    sorted(sol(272).closestKValues(root, target, k)),
                    sorted(best[:k]),
                )
        head = sol(426).treeToDoublyList(root)
        for i, node in enumerate(nodes):
            eq(
                426,
                (head, head.left, head.right),
                (node, nodes[i - 1], nodes[(i + 1) % size]),
            )
            head = head.right
    eq(426, sol(426).treeToDoublyList(None), None)
    for data in (
        [],
        [""],
        ["", "", "::", "12:3", "a#b", "换行\n", "\0"],
        [chr(i) for i in range(256)],
    ):
        eq(271, sol(271, cls="Codec").decode(sol(271, cls="Codec").encode(data)), data)
    for k in range(1, 5):
        for n in range(1, 8):
            eq(
                276,
                sol(276).numWays(n, k),
                sum(
                    all(not (p[i] == p[i + 1] == p[i + 2]) for i in range(n - 2))
                    for p in itertools.product(range(k), repeat=n)
                ),
            )
    for n in range(2, 14):
        for who in range(-1, n):
            obj = sol(277)
            obj.findCelebrity.__globals__["knows"] = lambda a, b: a == b or b == who
            eq(277, obj.findCelebrity(n), who)
    for s in strings("abc", 6):
        a = list(map(ord, s))
        orig = sorted(a)
        sol(280).wiggleSort(a)
        eq(
            280,
            (
                sorted(a),
                all(
                    (x <= y if i % 2 == 0 else x >= y)
                    for i, (x, y) in enumerate(zip(a, a[1:]))
                ),
            ),
            (orig, True),
        )
    for i, j in itertools.product(range(6), repeat=2):
        a, b = seq(i), seq(j)
        itr = sol(281, a, b, cls="ZigzagIterator")
        for row in itertools.zip_longest(a, b):
            for x in row:
                if x is not None:
                    eq(281, (itr.hasNext(), itr.next()), (True, x))
        eq(281, itr.hasNext(), False)
    inf = 2**31 - 1
    rooms = [
        [inf, -1, 0, inf],
        [inf, inf, inf, -1],
        [inf, -1, inf, -1],
        [0, -1, inf, inf],
    ]
    sol(286).wallsAndGates(rooms)
    eq(286, rooms, [[3, -1, 0, 1], [2, 2, 1, -1], [1, -1, 2, -1], [0, -1, 3, 4]])
    g = [[inf, -1, 0]]
    sol(286).wallsAndGates(g)
    eq(286, g, [[inf, -1, 0]])
    ab = sol(288, ["deer", "door", "cake", "card", "cake", "to"], cls="ValidWordAbbr")
    eq(
        288,
        [
            ab.isUnique(w)
            for w in ["dear", "cart", "cane", "make", "cake", "to", "deer"]
        ],
        [False, True, False, True, True, True, False],
    )
    for pat in strings("ab", 4):
        if not pat:
            continue
        for s in strings("xy", 5):
            if not s:
                continue

            def valid(cuts):
                pieces = [s[u:v] for u, v in zip((0,) + cuts, cuts + (len(s),))]
                return all(
                    (pat[i] == pat[j]) == (pieces[i] == pieces[j])
                    for i, j in itertools.combinations(range(len(pat)), 2)
                )

            eq(
                291,
                sol(291).wordPatternMatch(pat, s),
                any(
                    valid(c)
                    for c in itertools.combinations(range(1, len(s)), len(pat) - 1)
                ),
            )

    def flips(s):
        return [
            s[:i] + "--" + s[i + 2 :] for i in range(len(s) - 1) if s[i : i + 2] == "++"
        ]

    @functools.cache
    def wins(s):
        return any(not wins(t) for t in flips(s))

    for s in strings("+-", 10):
        eq(293, sorted(sol(293).generatePossibleNextMoves(s)), sorted(flips(s)))
        eq(294, sol(294).canWin(s), wins(s))
    for _ in range(120):
        m, n = rng.randrange(1, 7), rng.randrange(1, 7)
        cells = list(itertools.product(range(m), range(n)))
        friends = set(rng.sample(cells, rng.randint(1, len(cells))))
        grid = [[int((i, j) in friends) for j in range(n)] for i in range(m)]
        eq(
            296,
            sol(296).minTotalDistance(grid),
            min(sum(abs(x - i) + abs(y - j) for i, j in friends) for x, y in cells),
        )
        positions = rng.choices(cells, k=10)
        land = set()
        ans = []

        def adjacent(x, y):
            return {(x + 1, y), (x - 1, y), (x, y - 1), (x, y + 1)}

        for p in positions:
            land.add(p)
            left = land.copy()
            count = 0
            while left:
                count += 1
                todo = {left.pop()}
                while todo:
                    q = todo.pop()
                    found = adjacent(*q) & left
                    todo |= found
                    left -= found
            ans.append(count)
        eq(305, sol(305).numIslands2(m, n, list(map(list, positions))), ans)
        group = {positions[0]}
        for _ in range(20):
            group.update(adjacent(*rng.choice(sorted(group))) & land)
        image = [["1" if (i, j) in group else "0" for j in range(n)] for i in range(m)]
        x, y = zip(*group)
        eq(
            302,
            sol(302).minArea(image, *positions[0]),
            (max(x) - min(x) + 1) * (max(y) - min(y) + 1),
        )
        mat = [seq(n) for _ in range(m)]
        obj = sol(308, mat, cls="NumMatrix")
        for _ in range(20):
            x, y = rng.choice(cells)
            z = rng.randrange(-20, 20)
            obj.update(x, y, z)
            mat[x][y] = z
            i, j = rng.choice(cells)
            a, b = sorted([x, i])
            c, d = sorted([y, j])
            eq(
                308,
                obj.sumRegion(a, c, b, d),
                sum(sum(row[c : d + 1]) for row in mat[a : b + 1]),
            )
        b = [seq(4) for _ in range(n)]
        eq(
            311,
            sol(311).multiply(mat, b),
            [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in mat],
        )


def abbreviations(word):
    for mask in range(1 << len(word)):
        parts = []
        skip = 0
        for i, c in enumerate(word):
            if mask >> i & 1:
                if skip:
                    parts.append(str(skip))
                    skip = 0
                parts.append(c)
            else:
                skip += 1
        if skip:
            parts.append(str(skip))
        yield "".join(parts)


def part_c():
    tree = T(3, T(9, T(4), T(0)), T(8, T(1), T(7)))
    eq(314, sol(314).verticalOrder(tree), [[4], [9], [3, 0, 1], [8], [7]])
    eq(314, sol(314).verticalOrder(None), [])
    for _ in range(100):
        m, n = rng.randint(1, 5), rng.randint(1, 5)
        grid = [rng.choices(range(3), weights=[6, 3, 1], k=n) for _ in range(m)]
        grid[0][0] = 1
        buildings = sum(row.count(1) for row in grid)
        options = []
        for i, j in itertools.product(range(m), range(n)):
            if grid[i][j]:
                continue
            visited = {(i, j)}
            todo = [(i, j, 0)]
            distances = []
            for a, b, d in todo:
                for x, y in ((a + 1, b), (a, b - 1), (a, b + 1), (a - 1, b)):
                    if 0 <= x < m and 0 <= y < n and (x, y) not in visited:
                        visited.add((x, y))
                        if grid[x][y] == 0:
                            todo.append((x, y, d + 1))
                        if grid[x][y] == 1:
                            distances.append(d + 1)
            if len(distances) == buildings:
                options.append(sum(distances))
        eq(317, sol(317).shortestDistance(grid), min(options, default=-1))
    for word in ("a", "abcd", "abbc", "algorithm", "abcdefghijk"):
        valid = set(abbreviations(word))
        eq(320, sorted(sol(320).generateAbbreviations(word)), sorted(valid))
        for a in valid:
            eq(408, sol(408).validWordAbbreviation(word, a), True)
        for a in ["1", "0", "a01", "a", "01", "z", "999", "2b", "3x", "1l7"]:
            eq(408, sol(408).validWordAbbreviation(word, a), a in valid)
    for _ in range(90):
        length = rng.randrange(1, 8)
        words = set("".join(rng.choices("abc", k=length)) for _ in range(7))
        target = sorted(words)[0]
        words.remove(target)
        valid = set(abbreviations(target))
        for w in words:
            valid.difference_update(abbreviations(w))

        def cost(s):
            return len(re.findall("[a-z]|[0-9]+", s))

        out = sol(411).minAbbreviation(target, sorted(words) + [target + "z"])
        eq(411, (out in valid, cost(out)), (True, min(map(cost, valid))))
    eq(411, sol(411).minAbbreviation("abcdefghijkl", ["z"]), "12")
    for _ in range(300):
        a = seq(rng.randrange(1, 16))
        k = rng.randrange(-10, 11)
        eq(
            325,
            sol(325).maxSubArrayLen(a, k),
            max(
                (
                    j - i
                    for i in range(len(a))
                    for j in range(i + 1, len(a) + 1)
                    if sum(a[i:j]) == k
                ),
                default=0,
            ),
        )
    eq(333, sol(333).largestBSTSubtree(T(10, T(5, T(1), T(8)), T(15, None, T(7)))), 3)
    eq(333, sol(333).largestBSTSubtree(T(2, T(2), T(3))), 1)
    eq(333, sol(333).largestBSTSubtree(None), 0)
    for x, a, b in [
        ([1, [4, [6]]], 27, 17),
        ([[1, 1], 2, [1, 1]], 10, 8),
        ([-1, [5]], 9, 3),
        ([9], 9, 9),
    ]:
        items = list(map(Nested, x))
        eq(339, sol(339).depthSum(items), a)
        eq(364, sol(364).depthSumInverse(items), b)
    for size in range(1, 10):
        stream = sol(346, size, cls="MovingAverage")
        vals = seq(100)
        for i, v in enumerate(vals):
            segment = vals[max(0, i + 1 - size) : i + 1]
            eq(346, stream.next(v), sum(segment) / len(segment))
    for line in [
        [(i, 1) for i in range(3)],
        [(2, i) for i in range(3)],
        [(i, i) for i in range(3)],
        [(2 - i, i) for i in range(3)],
    ]:
        ttt = sol(348, 3, cls="TicTacToe")
        for i, (a, b) in enumerate(line):
            eq(348, ttt.move(a, b, 2), 2 if i == 2 else 0)
    ttt = sol(348, 2, cls="TicTacToe")
    eq(348, [ttt.move(*t) for t in [(0, 0, 1), (0, 1, 2), (1, 1, 1)]], [0, 0, 1])
    for i, v in enumerate((9, 56, 320, 1624, 7152, 26016, 72912, 140704, 140704), 1):
        eq(351, sol(351).numberOfPatterns(i, i), v)
    eq(351, sol(351).numberOfPatterns(4, 9), 389112)
    snake = sol(353, 3, 2, [[1, 2], [0, 1]], cls="SnakeGame")
    eq(353, [snake.move(c) for c in "RDRULU"], [0, 0, 1, 1, 2, -1])
    snake = sol(353, 2, 1, [[0, 1]], cls="SnakeGame")
    eq(353, [snake.move(c) for c in "RLRLR"], [1, 1, 1, 1, 1])
    for points, valid in [
        ([[1, 1], [2, 1]], True),
        ([[1, 1], [2, 2]], False),
        ([[1, 1], [2, 1], [2, 1]], True),
        ([[0, 1], [0, 2]], True),
    ]:
        eq(356, sol(356).isReflected(points), valid)
    for n in range(1, 9):
        for st in map("".join, itertools.combinations_with_replacement("abc", n)):
            for k in range(5):
                out = sol(358).rearrangeString(st, k)

                def fits(s):
                    return all(
                        s[i] != s[j]
                        for i in range(n)
                        for j in range(i + 1, min(i + k, n))
                    )

                @functools.cache
                def possible(rest, tail):
                    if not rest:
                        return True
                    return any(
                        possible(
                            rest.replace(c, "", 1), (tail + c)[1 - k :] if k > 1 else ""
                        )
                        for c in set(rest) - set(tail)
                    )

                eq(358, bool(out), possible(st, ""))
                if out:
                    eq(358, (sorted(out), fits(out)), (list(st), True))
    log = sol(359, cls="Logger")
    eq(
        359,
        [
            log.shouldPrintMessage(t, msg)
            for t, msg in [
                (1, "a"),
                (2, "b"),
                (10, "a"),
                (11, "a"),
                (11, "b"),
                (12, "b"),
            ]
        ],
        [True, True, False, True, False, True],
    )
    hits = sol(362, cls="HitCounter")
    history = []
    t = 1
    for _ in range(500):
        t += rng.randrange(9)
        for _ in range(rng.randrange(5)):
            hits.hit(t)
            history.append(t)
        eq(362, hits.getHits(t), sum(t - 300 < x for x in history))
    for _ in range(200):
        a, b, c = seq(3)
        data = sorted(seq(rng.randrange(1, 24)))
        eq(
            360,
            sol(360).sortTransformedArray(data, a, b, c),
            sorted(a * v * v + b * v + c for v in data),
        )
        m, n = rng.randint(1, 6), rng.randint(1, 6)
        grid = [rng.choices("WE0", k=n) for _ in range(m)]
        best = 0
        for x, y in itertools.product(range(m), range(n)):
            if grid[x][y] != "0":
                continue
            count = 0
            for u, v in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                i, j = x + u, y + v
                while 0 <= i < m and 0 <= j < n and grid[i][j] != "W":
                    count += grid[i][j] == "E"
                    i += u
                    j += v
            best = max(best, count)
        eq(361, sol(361).maxKilledEnemies(grid), best)
    eq(
        366,
        list(map(sorted, sol(366).findLeaves(T(1, T(2, T(4), T(5)), T(3))))),
        [[3, 4, 5], [2], [1]],
    )
    eq(366, sol(366).findLeaves(None), [])
    for k in [0, 1, 9, 99, 12999, 99999, 10**100 - 1, 10**80 + 8]:
        node = None
        for c in str(k)[::-1]:
            node = T(int(c), node)
        out = sol(369).plusOne(node)
        digits = []
        while out:
            digits.append(str(out.val))
            out = out.next
        eq(369, "".join(digits), str(k + 1))
    for _ in range(180):
        n = rng.randint(1, 30)
        updates = [
            [*sorted(rng.choices(range(n), k=2)), rng.randint(-8, 8)] for _ in range(20)
        ]
        eq(
            370,
            sol(370).getModifiedArray(n, updates),
            [sum(v for a, b, v in updates if a <= i <= b) for i in range(n)],
        )
    directory = sol(379, 12, cls="PhoneDirectory")
    free = set(range(12))
    for _ in range(200):
        k = rng.randrange(12)
        eq(379, directory.check(k), k in free)
        if rng.randrange(2):
            directory.release(k)
            free.add(k)
        else:
            p = directory.get()
            if free:
                eq(379, p in free, True)
                free.remove(p)
            else:
                eq(379, p, -1)
    for _ in range(300):
        words = ["a" * rng.randint(1, 6) for _ in range(rng.randint(1, 5))]
        rows, cols = rng.randint(1, 20), rng.randint(1, 20)
        offset = 0
        for _ in range(rows):
            avail = cols
            while len(words[offset % len(words)]) <= avail:
                avail -= len(words[offset % len(words)]) + 1
                offset += 1
        eq(418, sol(418).wordsTyping(words, rows, cols), offset // len(words))


def part_d():
    for words, ok in [
        (["abc", "b", "c"], True),
        (["ab", "b", "c"], False),
        (["ball", "area", "lead", "lady"], True),
        (["aa", "ab", "b"], False),
        (["abcd", "bnrt", "crmy", "dtye"], True),
    ]:
        eq(422, sol(422).validWordSquare(words), ok)
    for words in (
        ["ab", "ba", "aa"],
        ["abc", "bac", "cab", "ccc", "aaa"],
        ["a", "x"],
        ["area", "lead", "wall", "lady", "ball"],
    ):
        width = len(words[0])
        want = [
            v
            for v in itertools.product(words, repeat=width)
            if tuple(map("".join, zip(*v))) == v
        ]
        eq(425, sorted(map(tuple, sol(425).wordSquares(words))), sorted(want))

    def flat(root):
        ans = []
        queue = [root] if root else []
        for node in queue:
            ans.append((node.val, len(node.children)))
            queue.extend(node.children)
        return ans

    for size in (0, 1, 12, 100, 1000, 3000):
        nodes = [T(i % 19, []) for i in range(size)]
        for i in range(1, size):
            nodes[(i - 1) if size >= 1000 else rng.randrange(i)].children.append(
                nodes[i]
            )
        root = nodes[0] if nodes else None
        original = flat(root)
        for n, a, b in [(428, "serialize", "deserialize"), (431, "encode", "decode")]:
            data = getattr(sol(n, cls="Codec"), a)(root)
            restored = getattr(sol(n, cls="Codec"), b)(data)
            eq(n, flat(restored), original)
    for _ in range(120):

        def ternary(depth):
            if depth == 0 or rng.random() < 0.25:
                c = rng.choice("TF0234")
                return c, c
            a, va = ternary(depth - 1)
            b, vb = ternary(depth - 1)
            return (
                ("T?" + a + ":" + b, va)
                if rng.randrange(2)
                else ("F?" + a + ":" + b, vb)
            )

        s, v = ternary(7)
        eq(439, sol(439).parseTernary(s), v)
    for _ in range(100):
        n = rng.randint(1, 5)
        vals = list(range(1, n + 1))
        rng.shuffle(vals)
        children = [
            order
            for i in range(1, n + 1)
            for order in itertools.combinations(vals, i)
            if rng.random() < 0.3
        ]
        possible = [
            v
            for v in itertools.permutations(vals)
            if all([x for x in v if x in u] == list(u) for u in children)
        ]
        eq(
            444,
            sol(444).sequenceReconstruction(vals, list(map(list, children))),
            bool(
                set(itertools.chain.from_iterable(children)) == set(vals)
                and len(possible) == 1
            ),
        )

    @functools.cache
    def settle(bal):
        if not bal:
            return 0
        x = bal[0]
        return 1 + min(
            settle(tuple(sorted(v for v in bal[1:i] + bal[i + 1 :] + (x + y,) if v)))
            for i, y in enumerate(bal)
            if x * y < 0
        )

    for _ in range(140):
        tx = [[*rng.sample(range(7), 2), rng.randint(1, 7)] for _ in range(7)]
        debt = [0] * 7
        for x, y, v in tx:
            debt[x] += v
            debt[y] -= v
        eq(465, sol(465).minTransfers(tx), settle(tuple(sorted(v for v in debt if v))))
    eq(465, sol(465).minTransfers([[i, i + 1, 1] for i in range(0, 12, 2)]), 6)
    for pts, ok in [
        ([[0, 0], [1, 0], [2, 0], [2, 2], [0, 2]], True),
        ([[0, 0], [2, 0], [2, 2], [1, 1], [0, 2]], False),
        ([[0, 0], [1, 3], [3, 0]], True),
    ]:
        eq(469, sol(469).isConvex(pts), ok)
        eq(469, sol(469).isConvex(pts[::-1]), ok)

    @functools.cache
    def length(w):
        costs = [len(w)]
        for i in range(1, len(w)):
            costs.append(length(w[:i]) + length(w[i:]))
            if w[:i] * (len(w) // i) == w:
                costs.append(length(w[:i]) + 2 + len(str(len(w) // i)))
        return min(costs)

    for s in list(strings("ab", 8))[1:] + [
        "abbbabbbcabbbabbbc",
        "abc" * 50,
        "a" * 100,
        "aaabaaaaabaaa",
    ]:
        value = sol(471).encode(s)
        expanded = value
        while "[" in expanded:
            old = expanded
            expanded = re.sub(
                r"(\d+)\[([a-z]+)\]", lambda m: int(m[1]) * m[2], expanded
            )
            assert expanded != old
        eq(471, (expanded, len(value)), (s, length(s)))
    for n in range(2, 8):
        first = {}
        for p in itertools.permutations(range(1, n + 1)):
            key = "".join("D" if x > y else "I" for x, y in zip(p, p[1:]))
            first.setdefault(key, list(p))
        for s, perm in first.items():
            eq(484, sol(484).findPermutation(s), perm)
    for s in strings("01", 9):
        best = max(
            (
                j - i
                for i in range(len(s) + 1)
                for j in range(i, len(s) + 1)
                if s[i:j].count("0") <= 1
            ),
            default=0,
        )
        eq(487, sol(487).findMaxConsecutiveOnes(list(map(int, s))), best)


class Robot:
    delta = ((-1, 0), (0, 1), (1, 0), (0, -1))

    def __init__(self, land, p):
        self.land = land
        self.p = p
        self.dir = 0
        self.done = set()

    def clean(self):
        assert self.p not in self.done
        self.done.add(self.p)

    def turnRight(self):
        self.dir = (self.dir + 1) % 4

    def turnLeft(self):
        self.dir = (self.dir - 1) % 4

    def move(self):
        p = tuple(map(sum, zip(self.p, self.delta[self.dir])))
        if p not in self.land:
            return False
        self.p = p
        return True


def part_e():
    for cells in (
        {(0, 0)},
        {(i, 0) for i in range(5000)},
        {(x, y) for x in range(16) for y in range(18) if x % 3 or y % 2},
    ):
        start = min(cells)
        bot = Robot(cells, start)
        sol(489).cleanRoom(bot)
        eq(489, (bot.done, bot.p, bot.dir), (cells, start, 0))
    # Independent reference with a queue of individual single-cell moves and velocity.
    for _ in range(130):
        m, n = rng.randint(2, 6), rng.randint(2, 6)
        grid = [rng.choices([0, 1], weights=[7, 3], k=n) for _ in range(m)]
        a, b = rng.sample(list(itertools.product(range(m), range(n))), 2)
        grid[a[0]][a[1]] = grid[b[0]][b[1]] = 0

        def paths(hole):
            now = {(a, None): ""}
            seen = set()
            dist = 0
            while now:
                nxt = {}
                results = []
                for (p, d), s in now.items():
                    if (p, d) in seen:
                        continue
                    seen.add((p, d))

                    def move(i):
                        x, y = p[0] + Robot.delta[i][0], p[1] + Robot.delta[i][1]
                        return (
                            (x, y)
                            if 0 <= x < m and 0 <= y < n and not grid[x][y]
                            else None
                        )

                    stopped = d is None or move(d) is None
                    if p == b and (stopped or hole):
                        results.append(s)
                        continue
                    for k in range(4) if stopped else [d]:
                        dest = move(k)
                        if dest:
                            item = (dest, k)
                            cand = s + ("urdl"[k] if stopped else "")
                            nxt[item] = min(cand, nxt.get(item, cand))
                if results:
                    return dist, min(results)
                dist += 1
                now = nxt
            return -1, "impossible"

        want = paths(False)[0]
        eq(490, sol(490).hasPath(grid, list(a), list(b)), want >= 0)
        eq(505, sol(505).shortestDistance(grid, list(a), list(b)), want)
        eq(499, sol(499).findShortestWay(grid, list(a), list(b)), paths(True)[1])
    words = [
        "like",
        "god",
        "internal",
        "me",
        "internet",
        "interval",
        "intension",
        "face",
        "intrusion",
    ]
    eq(
        527,
        sol(527).wordsAbbreviation(words),
        ["l2e", "god", "internal", "me", "i6t", "interval", "inte4n", "f2e", "intr4n"],
    )
    for _ in range(100):
        words = list(
            dict.fromkeys(
                "".join(rng.choices("abc", k=rng.randint(2, 10))) for _ in range(35)
            )
        )

        def abbr(w, k):
            return w[:k] + str(len(w) - k - 1) + w[-1] if k + 2 < len(w) else w

        pos = [1] * len(words)
        while True:
            labels = [abbr(w, k) for w, k in zip(words, pos)]
            conflict = [i for i, x in enumerate(labels) if labels.count(x) > 1]
            if not conflict:
                break
            for i in conflict:
                pos[i] += 1
        eq(527, sol(527).wordsAbbreviation(words), labels)
        m, n = rng.randint(1, 7), rng.randint(1, 7)
        pic = [rng.choices("BW", k=n) for _ in range(m)]
        for k in range(1, min(m, n) + 1):
            want = 0
            for j in range(n):
                rows = [row for row in pic if row[j] == "B"]
                if (
                    len(rows) == k
                    and rows[0].count("B") == k
                    and all(r == rows[0] for r in rows)
                ):
                    want += k
            eq(533, sol(533).findBlackPixel(pic, k), want)
            if k == 1:
                eq(531, sol(531).findLonelyPixel(pic), want)
    for s, root in [
        ("", None),
        ("-45", T(-45)),
        ("4(2(3)(1))(6(5))", T(4, T(2, T(3), T(1)), T(6, T(5)))),
        ("-1()(-7)", T(-1, None, T(-7))),
    ]:
        eq(536, plain(sol(536).str2tree(s)), plain(root))
    cur = sol(536).str2tree("0(" * 9000 + "1" + ")" * 9000)
    for i in range(9000):
        assert cur.val == 0 and cur.right is None
        cur = cur.left
    eq(536, cur.val, 1)
    for k in range(1, 13):
        n = 1 << k
        a = list(map(str, range(1, n + 1)))
        while len(a) > 1:
            a = [f"({x},{y})" for x, y in zip(a[: len(a) // 2], reversed(a))]
        eq(544, sol(544).findContestMatch(n), a[0])
    for tree, want in [
        (T(1), [1]),
        (T(1, None, T(2, T(3), T(4))), [1, 3, 4, 2]),
        (T(1, T(2, T(3)), T(4, None, T(5))), [1, 2, 3, 5, 4]),
    ]:
        eq(545, sol(545).boundaryOfBinaryTree(tree), want)
    for _ in range(220):
        a = rng.choices(range(-2, 3), k=rng.randint(1, 18))
        valid = any(
            len({sum(a[:i]), sum(a[i + 1 : j]), sum(a[j + 1 : k]), sum(a[k + 1 :])})
            == 1
            for i, j, k in itertools.combinations(range(1, len(a) - 1), 3)
            if j - i >= 2 and k - j >= 2
        )
        eq(548, sol(548).splitArray(a), valid)
    eq(548, sol(548).splitArray([0] * 7), True)
    for _ in range(150):
        size = rng.randint(1, 28)
        nodes = [T(rng.randint(0, 5)) for _ in range(size)]
        near = collections.defaultdict(list)
        for i in range(1, size):
            child, parent = nodes[i], nodes[(i - 1) // 2]
            if i % 2:
                parent.left = child
            else:
                parent.right = child
            near[parent].append(child)
            near[child].append(parent)

        def longest(node, down):
            children = [node.left, node.right] if down else near[node]
            return 1 + max(
                (longest(c, down) for c in children if c and c.val == node.val + 1),
                default=0,
            )

        eq(
            298,
            sol(298).longestConsecutive(nodes[0]),
            max(longest(v, True) for v in nodes),
        )
        eq(
            549,
            sol(549).longestConsecutive(nodes[0]),
            max(longest(v, False) for v in nodes),
        )
    for _ in range(100):
        a = [
            "".join(rng.choices("abc", k=rng.randint(1, 5)))
            for _ in range(rng.randint(1, 5))
        ]
        eq(
            555,
            sol(555).splitLoopedString(a),
            max(
                s[i:] + s[:i]
                for choice in itertools.product(*[(w, w[::-1]) for w in a])
                for s in ["".join(choice)]
                for i in range(len(s))
            ),
        )
        m, n = rng.randint(1, 7), rng.randint(1, 7)
        mat = [rng.choices(range(2), k=n) for _ in range(m)]
        best = 0
        for i, j in itertools.product(range(m), range(n)):
            for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
                steps = 0
                x, y = i, j
                while 0 <= x < m and 0 <= y < n and mat[x][y]:
                    steps += 1
                    x += dx
                    y += dy
                best = max(best, steps)
        eq(562, sol(562).longestLine(mat), best)
        flights = [
            [int(i != j and rng.random() < 0.5) for j in range(n)] for i in range(n)
        ]
        days = [rng.choices(range(8), k=m) for _ in range(n)]

        @functools.cache
        def holiday(i, t):
            if t == m:
                return 0
            return max(
                days[j][t] + holiday(j, t + 1)
                for j in range(n)
                if j == i or flights[i][j]
            )

        eq(568, sol(568).maxVacationDays(flights, days), holiday(0, 0))
        tree, animal, *nuts = rng.sample(
            list(itertools.product(range(6), repeat=2)), rng.randint(3, 7)
        )

        def d(a, b):
            return sum(abs(x - y) for x, y in zip(a, b))

        eq(
            573,
            sol(573).minDistance(6, 6, tree, animal, nuts),
            min(
                d(animal, p[0]) + d(p[0], tree) + sum(2 * d(tree, x) for x in p[1:])
                for p in itertools.permutations(nuts)
            ),
        )
    eq(582, sorted(sol(582).killProcess([1, 3, 10, 5], [3, 0, 5, 3], 5)), [5, 10])
    eq(
        582,
        len(sol(582).killProcess(list(range(1, 50001)), list(range(50000)), 1)),
        50000,
    )
    fs = sol(588, cls="FileSystem")
    eq(588, fs.ls("/"), [])
    fs.mkdir("/a/b/c")
    fs.mkdir("/a/b/c")
    fs.addContentToFile("/a/b/c/d", "hello")
    fs.addContentToFile("/a/b/c/d", " world")
    fs.addContentToFile("/a/b/c/a", "")
    fs.addContentToFile("/foo", "at root")
    eq(588, fs.ls("/"), ["a", "foo"])
    eq(588, fs.ls("/a/b/c"), ["a", "d"])
    eq(588, fs.ls("/a/b/c/d"), ["d"])
    eq(588, fs.readContentFromFile("/a/b/c/d"), "hello world")
    eq(588, fs.readContentFromFile("/foo"), "at root")


def run():
    counts.clear()
    rng.seed(600)
    for test in (part_a, part_b, part_c, part_d, part_e):
        test()
    paths = {
        int(p.parent.name): p
        for p in BASE.glob("*/solution.py")
        if p.parent.name.isdigit() and not (p.parent / "main.py").is_file()
    }
    assert set(paths) == set(counts) and len(counts) == 104, sorted(
        set(paths) ^ set(counts)
    )
    return {
        str(n): dict(
            python3=sha256(paths[n].read_bytes()).hexdigest(),
            extra=counts[n],
            public=0,
            local_passed=True,
        )
        for n in sorted(counts)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    print("Locally passed", len(report), "problems,", sum(counts.values()), "checks")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
