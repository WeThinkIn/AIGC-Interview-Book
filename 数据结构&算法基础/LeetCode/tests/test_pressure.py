"""Adversarial depths, skewed input and upper bounds for Hot 100 candidates."""

import runpy
import unittest
from test_hot100 import solution_path, ListNode, TreeNode, linked, collect


def solve(n, cls="Solution", *values):
    return runpy.run_path(
        str(solution_path(n)),
        init_globals={"TreeNode": TreeNode, "ListNode": ListNode, "Node": ListNode},
    )[cls](*values)


def skew(size, value=lambda i: i):
    root = None
    for i in reversed(range(size)):
        root = TreeNode(value(i), right=root)
    return root


class UpperBounds(unittest.TestCase):
    def test_derivatives_of_postorder(self):
        tree = skew(10000, lambda i: 1)
        self.assertEqual(solve(543).diameterOfBinaryTree(tree), 9999)
        self.assertEqual(solve(104).maxDepth(tree), 10000)
        self.assertEqual(solve(124).maxPathSum(skew(30000, lambda i: 1)), 30000)
        self.assertEqual(solve(437).pathSum(skew(1000, lambda i: 0), 0), 500500)
        root = skew(100000)
        first = root.right.right
        end = first
        while end.right:
            end = end.right
        self.assertIs(solve(236).lowestCommonAncestor(root, first, end), first)

    def test_iterative_bst(self):
        root = skew(10000)
        self.assertIs(solve(98).isValidBST(root), True)
        self.assertEqual(solve(230).kthSmallest(root, 10000), 9999)
        seq = list(range(3000))
        node = solve(105).buildTree(seq, seq)
        for i in seq:
            self.assertIsNone(node.left)
            self.assertEqual(node.val, i)
            node = node.right
        self.assertIsNone(node)

    def test_long_linked_lists(self):
        head, nodes = linked(range(50000, 0, -1))
        result = collect(solve(148).sortList(head))
        self.assertEqual(result, nodes[::-1])
        large, chain = linked(range(5000))
        answer = collect(solve(25).reverseKGroup(large, 4999))
        self.assertEqual(answer, chain[:-1][::-1] + chain[-1:])
        head, chain = linked([3] * 10000)
        chain[-1].next = chain[4123]
        self.assertIs(solve(142).detectCycle(head), chain[4123])
        self.assertTrue(solve(141).hasCycle(head))

    def test_sequences(self):
        self.assertEqual(
            solve(1143).longestCommonSubsequence("ab" * 500, "ba" * 500), 999
        )
        self.assertEqual(solve(72).minDistance("a" * 500, "z" * 500), 500)
        self.assertEqual(solve(5).longestPalindrome("q" * 1000), "q" * 1000)
        self.assertEqual(
            solve(32).longestValidParentheses("(" * 15000 + ")" * 15000), 30000
        )
        self.assertEqual(solve(76).minWindow("a" * 99999 + "b", "aab"), "aab")
        self.assertEqual(
            solve(438).findAnagrams("a" * 30000, "a" * 15000), list(range(15001))
        )
        self.assertEqual(
            solve(139).wordBreak("a" * 299 + "b", ["a" * i for i in range(1, 21)]),
            False,
        )
        self.assertEqual(solve(394).decodeString("100[100[abcdef]]"), "abcdef" * 10000)

    def test_arrays(self):
        self.assertEqual(
            solve(128).longestConsecutive(list(range(100000, 0, -1))), 100000
        )
        self.assertEqual(solve(15).threeSum([0] * 3000), [[0, 0, 0]])
        self.assertEqual(
            solve(41).firstMissingPositive(list(range(100000, 0, -1))), 100001
        )
        self.assertEqual(solve(42).trap([100000] + [0] * 19998 + [100000]), 1999800000)
        self.assertEqual(solve(11).maxArea([10000] * 100000), 999990000)
        self.assertEqual(
            solve(239).maxSlidingWindow(list(range(100000)), 50000),
            list(range(49999, 100000)),
        )
        self.assertEqual(solve(84).largestRectangleArea([10000] * 100000), 10**9)
        self.assertEqual(
            solve(739).dailyTemperatures([30] * 99999 + [100]),
            list(range(99999, -1, -1)),
        )
        self.assertEqual(solve(560).subarraySum([0] * 20000, 0), 200010000)
        self.assertEqual(solve(300).lengthOfLIS(list(range(5000))), 5000)
        self.assertEqual(solve(322).coinChange([1, 10000, 2**31 - 1], 10000), 1)
        self.assertTrue(solve(416).canPartition([100] * 200))

    def test_design(self):
        cache = solve(146, "LRUCache", 3000)
        for i in range(100000):
            key = i % 10001
            cache.put(key, i)
            self.assertEqual(cache.get(key), i)
        trie = solve(208, "Trie")
        trie.insert("a" * 2000)
        self.assertTrue(trie.search("a" * 2000))
        self.assertTrue(trie.startsWith("a" * 1999))
        self.assertFalse(trie.search("a" * 1999))
        median = solve(295, "MedianFinder")
        for i in range(49999):
            median.addNum(i)
        self.assertEqual(median.findMedian(), 24999)

    def test_backtracking(self):
        self.assertEqual(len(solve(131).partition("a" * 16)), 32768)
        self.assertEqual(len(solve(22).generateParenthesis(8)), 1430)
        self.assertEqual(len(solve(51).solveNQueens(9)), 352)
        self.assertEqual(len(solve(46).permute(list(range(6)))), 720)
        self.assertEqual(len(solve(78).subsets(list(range(10)))), 1024)


if __name__ == "__main__":
    unittest.main(verbosity=2)
