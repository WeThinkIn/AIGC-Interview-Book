"""首批十题。只用标准库，测试通过也不会向力扣发起请求。"""

import random
import runpy
import unittest
from itertools import product
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(number, alternative=False):
    if (ROOT / "problems").is_dir():
        file = "alternative.py" if alternative else "solution.py"
        (path,) = (ROOT / "problems").glob(f"{number:04d}-*/{file}")
    else:
        import json

        scope = "alternatives" if alternative else "pilot"
        rows = json.loads((ROOT / f"reports/python3_{scope}.json").read_text())["questions"]
        row = next(x for x in rows if int(x["question_id"]) == number)
        folder = "alternatives" if alternative else "python3"
        path = ROOT / "staged" / folder / row["python_solution"]
    return runpy.run_path(str(path))["LRUCache" if number == 146 else "Solution"]


class ListNode:
    def __init__(self, val=0, next=None):
        self.val, self.next = val, next


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right


class PilotTests(unittest.TestCase):
    alternative = False

    def implementation(self, n):
        return load(n, self.alternative)

    def test_0001(self):
        solve = self.implementation(1)().twoSum
        for nums, target, pair in [
            ([2, 7, 11, 15], 9, [0, 1]),
            ([3, 2, 4], 6, [1, 2]),
            ([3, 3], 6, [0, 1]),
            ([-3, 4, 8, 2], 6, [1, 3]),
            ([0, 7, 0], 0, [0, 2]),
            ([-(10**9), 10**9], 0, [0, 1]),
        ]:
            self.assertEqual(sorted(solve(nums, target)), pair)
        rng = random.Random(101)
        for _ in range(600):
            nums = [rng.randrange(-50, 51) for _ in range(rng.randrange(2, 22))]
            target = sum(rng.sample(nums, 2))
            valid = {
                (i, j) for j in range(len(nums)) for i in range(j) if nums[i] + nums[j] == target
            }
            self.assertIn(tuple(sorted(solve(nums, target))), valid)
        self.assertEqual(sorted(solve([0] * 9998 + [4, 6], 10)), [9998, 9999])

    def test_0003(self):
        solve = self.implementation(3)().lengthOfLongestSubstring
        for s, n in [
            ("abcabcbb", 3),
            ("bbbbb", 1),
            ("pwwkew", 3),
            ("", 0),
            ("abba", 2),
            ("a b! a", 4),
            ("你我你他", 3),
            ("ab" * 50000, 2),
        ]:
            self.assertEqual(solve(s), n, s[:30])
        for length in range(8):
            for s in map("".join, product("ab ", repeat=length)):
                best = max(
                    j - i
                    for i in range(length + 1)
                    for j in range(i, length + 1)
                    if len(set(s[i:j])) == j - i
                )
                self.assertEqual(solve(s), best, s)

    def test_0020(self):
        solve = self.implementation(20)().isValid
        for s, valid in [
            ("()", True),
            ("()[]{}", True),
            ("(]", False),
            ("([])", True),
            ("([)]", False),
            ("[", False),
            (")(", False),
            ("{[]}", True),
            ("(" * 5000 + ")" * 5000, True),
            ("[" * 10000, False),
        ]:
            self.assertIs(solve(s), valid)
        # 任意非空合法串中都存在可直接消去的一对相邻括号。
        for n in range(1, 7):
            for s in map("".join, product("()[]{}", repeat=n)):
                reduced = s
                while True:
                    nxt = reduced.replace("()", "").replace("[]", "").replace("{}", "")
                    if nxt == reduced:
                        break
                    reduced = nxt
                self.assertIs(solve(s), not reduced, s)

    def test_0206(self):
        solve = self.implementation(206)().reverseList
        for values in [[1, 2, 3, 4, 5], [1, 2], [], [1], [0] * 5000] + [
            [i % 3 for i in range(n)] for n in range(2, 80)
        ]:
            nodes = [ListNode(value) for value in values]
            for a, b in zip(nodes, nodes[1:]):
                a.next = b
            head = nodes[0] if nodes else None
            for order in (nodes[::-1], nodes):
                head = solve(head)
                node = head
                for expected in order:
                    self.assertIs(node, expected)
                    node = node.next
                self.assertIsNone(node)

    def test_0102(self):
        solve = self.implementation(102)().levelOrder
        t = TreeNode(3, TreeNode(9), TreeNode(20, TreeNode(15), TreeNode(7)))
        self.assertEqual(solve(t), [[3], [9, 20], [15, 7]])
        self.assertEqual(solve(TreeNode(1)), [[1]])
        self.assertEqual(solve(None), [])
        rng = random.Random(102)
        for n in range(1, 101):
            nodes = [TreeNode(rng.randint(-30, 30)) for _ in range(n)]
            slots = [(nodes[0], "left"), (nodes[0], "right")]
            for node in nodes[1:]:
                parent, side = slots.pop(rng.randrange(len(slots)))
                setattr(parent, side, node)
                slots.extend([(node, "left"), (node, "right")])
            rows = []

            def visit(node, depth):
                if node:
                    if len(rows) == depth:
                        rows.append([])
                    rows[depth].append(node.val)
                    visit(node.left, depth + 1)
                    visit(node.right, depth + 1)

            visit(nodes[0], 0)
            self.assertEqual(solve(nodes[0]), rows)
        root = None
        for _ in range(2000):
            root = TreeNode(1, right=root)
        self.assertEqual(solve(root), [[1]] * 2000)

    def test_0200(self):
        solve = self.implementation(200)().numIslands
        for grid, count in [
            (["11110", "11010", "11000", "00000"], 1),
            (["11000", "11000", "00100", "00011"], 3),
            (["10", "01"], 2),
            (["0"], 0),
            (["1" * 300] * 300, 1),
        ]:
            self.assertEqual(solve(list(map(list, grid))), count)
        # 逐个合并上方和左侧的陆地，最终不同根节点的个数等于连通块数。
        for bits in product("01", repeat=9):
            parent = {}

            def root(i):
                while parent[i] != i:
                    i = parent[i]
                return i

            for i, bit in enumerate(bits):
                if bit == "1":
                    parent[i] = i
                    for j in (i - 3, i - 1 if i % 3 else -1):
                        if j in parent:
                            parent[root(j)] = root(i)
            expected = len({root(i) for i in parent})
            self.assertEqual(solve([list(bits[j : j + 3]) for j in range(0, 9, 3)]), expected)

    def test_0207(self):
        solve = self.implementation(207)().canFinish
        self.assertIs(solve(2, [[1, 0]]), True)
        self.assertIs(solve(2, [[1, 0], [0, 1]]), False)
        self.assertIs(solve(1, []), True)
        self.assertIs(solve(3, [[2, 2]]), False)
        chain = [[i, i - 1] for i in range(1, 2000)]
        self.assertIs(solve(2000, chain), True)
        self.assertIs(solve(2000, chain + [[0, 1999]]), False)
        rng = random.Random(104)
        for _ in range(350):
            n = rng.randrange(1, 11)
            edges = rng.sample(list(product(range(n), repeat=2)), rng.randrange(n * n + 1))
            reach = [[False] * n for _ in range(n)]
            for course, prerequisite in edges:
                reach[prerequisite][course] = True
            for via in range(n):
                for start in range(n):
                    for end in range(n):
                        reach[start][end] |= reach[start][via] and reach[via][end]
            self.assertIs(solve(n, list(map(list, edges))), not any(reach[i][i] for i in range(n)))

    def test_0070(self):
        solve = self.implementation(70)().climbStairs
        for n in range(1, 46):
            self.assertEqual(solve(n), sum(comb(n - twos, twos) for twos in range(n // 2 + 1)))

    def test_0146(self):
        cache_type = self.implementation(146)
        cache = cache_type(2)
        ops = [
            ("put", 1, 1),
            ("put", 2, 2),
            ("get", 1),
            ("put", 3, 3),
            ("get", 2),
            ("put", 4, 4),
            ("get", 1),
            ("get", 3),
            ("get", 4),
        ]
        self.assertEqual(
            [getattr(cache, name)(*args) for name, *args in ops],
            [None, None, 1, None, -1, None, -1, 3, 4],
        )
        rng = random.Random(105)
        for capacity in range(1, 8):
            cache, order, values = cache_type(capacity), [], {}
            for _ in range(3000):
                key = rng.randrange(12)
                if rng.randrange(2):
                    self.assertEqual(values.get(key, -1), cache.get(key))
                    if key not in values:
                        continue
                else:
                    value = rng.randrange(101)
                    self.assertIsNone(cache.put(key, value))
                    values[key] = value
                if key in order:
                    order.remove(key)
                order.append(key)
                if len(order) > capacity:
                    del values[order.pop(0)]

    def test_0215(self):
        solve = self.implementation(215)().findKthLargest
        rng = random.Random(106)
        cases = [
            [3, 2, 1, 5, 6, 4],
            [3, 2, 3, 1, 2, 4, 5, 5, 6],
            [7] * 100000,
            list(range(1000)),
            list(range(999, -1, -1)),
            [-10000, 0, 10000],
            [i % 7 for i in range(701)],
            [10000, -10000] * 50000,
        ]
        cases.extend([rng.choices(range(-20, 21), k=rng.randrange(1, 44)) for _ in range(300)])
        for nums in cases:
            ordered = sorted(nums)
            ks = (
                range(1, len(nums) + 1) if len(nums) <= 50 else {1, len(nums), (len(nums) + 1) // 2}
            )
            for k in ks:
                self.assertEqual(solve(nums[:], k), ordered[-k], (nums[:20], k))


if __name__ == "__main__":
    unittest.main(verbosity=2)
