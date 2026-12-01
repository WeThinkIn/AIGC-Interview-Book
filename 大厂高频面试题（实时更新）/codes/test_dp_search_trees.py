import bisect
import itertools
import math
import unittest
from functools import lru_cache

import backtracking_algorithms as backtrack
import dynamic_programming as dp
import search_algorithms as search
from tree_algorithms import TreeNode, bst_delete, bst_neighbors, lowest_common_ancestor


def all_subsequences(values):
    return [
        tuple(values[i] for i in range(len(values)) if mask & (1 << i))
        for mask in range(1 << len(values))
    ]


def build_tree(values):
    root = None
    for value in values:
        if root is None:
            root = TreeNode(value)
            continue
        node = root
        while True:
            side = "left" if value < node.key else "right"
            child = getattr(node, side)
            if child is None:
                setattr(node, side, TreeNode(value))
                break
            node = child
    return root


def inorder(root):
    result, stack, node = [], [], root
    identities = set()
    while stack or node is not None:
        while node is not None:
            if node in identities:
                raise AssertionError("cycle or shared child")
            identities.add(node)
            stack.append(node)
            node = node.left
        node = stack.pop()
        result.append(node.key)
        node = node.right
    return result


class SearchTests(unittest.TestCase):
    def test_binary_and_two_sum_exhaustive(self):
        for length in range(7):
            for values in itertools.combinations_with_replacement(range(-2, 3), length):
                for target in range(-5, 6):
                    expected = bisect.bisect_left(values, target)
                    for function in (
                        search.lower_bound_open,
                        search.lower_bound_closed,
                        search.lower_bound_half_open,
                    ):
                        self.assertEqual(function(values, target), expected)
                    pairs = [
                        (i, j)
                        for i in range(length)
                        for j in range(i + 1, length)
                        if values[i] + values[j] == target
                    ]
                    actual = search.sorted_two_sum(values, target)
                    self.assertIn(actual, pairs if pairs else [None])

    def test_window_and_insertion_stability(self):
        for length in range(7):
            for values in itertools.product(range(3), repeat=length):
                for limit in range(5):
                    expected = max(
                        [0]
                        + [
                            end - start
                            for start in range(length)
                            for end in range(start + 1, length + 1)
                            if sum(values[start:end]) <= limit
                        ]
                    )
                    self.assertEqual(
                        search.longest_bounded_sum(values, limit), expected
                    )
                records = [(value, index) for index, value in enumerate(values)]
                self.assertEqual(
                    search.insertion_sort(records.copy(), key=lambda item: item[0]),
                    sorted(records, key=lambda item: item[0]),
                )

    def test_parentheses_against_balance_oracle(self):
        def balanced(piece):
            balance = 0
            for character in piece:
                balance += 1 if character == "(" else -1
                if balance < 0:
                    return False
            return balance == 0

        for length in range(10):
            for characters in itertools.product("()", repeat=length):
                text = "".join(characters)
                best = max(
                    [0]
                    + [
                        end - start
                        for start in range(length)
                        for end in range(start + 1, length + 1)
                        if balanced(text[start:end])
                    ]
                )
                self.assertEqual(search.longest_valid_parentheses(text), best)
                self.assertEqual(search.valid_brackets(text), balanced(text))
        self.assertTrue(search.valid_brackets("{[()]}"))
        self.assertFalse(search.valid_brackets("([)]"))


class BacktrackTests(unittest.TestCase):
    def test_enumerations_against_itertools(self):
        for size in range(7):
            values = list(range(size))
            self.assertEqual(
                {tuple(part) for part in backtrack.subsets(values)},
                set(all_subsequences(values)),
            )
            self.assertEqual(
                set(backtrack.permutations(values)), set(itertools.permutations(values))
            )
            for count in range(size + 2):
                self.assertEqual(
                    backtrack.combinations(size, count),
                    list(itertools.combinations(range(1, size + 1), count)),
                )
        for count in range(11):
            possible = list(itertools.combinations(range(1, 10), count))
            for target in range(47):
                self.assertEqual(
                    backtrack.combination_sum_three(count, target),
                    [part for part in possible if sum(part) == target],
                )
        self.assertEqual(
            backtrack.phone_combinations("27"),
            [a + b for a, b in itertools.product("abc", "pqrs")],
        )

    def test_palindrome_partition_by_all_cut_sets(self):
        for size in range(7):
            for characters in itertools.product("ab", repeat=size):
                text = "".join(characters)
                expected = set()
                for mask in range(1 << max(0, size - 1)):
                    ends = (
                        [0]
                        + [i for i in range(1, size) if mask & (1 << (i - 1))]
                        + [size]
                    )
                    parts = (
                        tuple(text[a:b] for a, b in zip(ends, ends[1:])) if size else ()
                    )
                    if all(part == part[::-1] for part in parts):
                        expected.add(parts)
                self.assertEqual(
                    {tuple(parts) for parts in backtrack.palindrome_partitions(text)},
                    expected,
                )

    def test_queens_known_counts_and_constraints(self):
        for size, count in enumerate([1, 1, 0, 0, 2, 10, 4, 40, 92]):
            solutions = backtrack.n_queens(size)
            self.assertEqual(len(set(solutions)), count)
            for solution in solutions:
                self.assertEqual(len(set(solution)), size)
                self.assertEqual(
                    len({row - column for row, column in enumerate(solution)}), size
                )
                self.assertEqual(
                    len({row + column for row, column in enumerate(solution)}), size
                )


class DynamicTests(unittest.TestCase):
    def test_sequence_lengths_against_subsequence_enumeration(self):
        words = [
            "".join(chars)
            for size in range(5)
            for chars in itertools.product("ab", repeat=size)
        ]
        for first in words:
            subsequences = all_subsequences(first)
            expected = max(len(part) for part in subsequences if part == part[::-1])
            self.assertEqual(dp.longest_palindrome_subsequence(first), expected)
            palindromes = [
                first[i:j]
                for i in range(len(first))
                for j in range(i + 1, len(first) + 1)
                if first[i:j] == first[i:j][::-1]
            ]
            self.assertEqual(
                dp.longest_palindrome_substring(first),
                max(palindromes, key=len, default=""),
            )
            for second in words:
                common = set(subsequences) & set(all_subsequences(second))
                self.assertEqual(dp.lcs_length(first, second), max(map(len, common)))

                @lru_cache(None)
                def edits(i, j):
                    if i == len(first):
                        return len(second) - j
                    if j == len(second):
                        return len(first) - i
                    if first[i] == second[j]:
                        return edits(i + 1, j + 1)
                    return 1 + min(
                        edits(i + 1, j), edits(i, j + 1), edits(i + 1, j + 1)
                    )

                self.assertEqual(dp.edit_distance(first, second), edits(0, 0))
        for size in range(7):
            for values in itertools.product(range(-1, 2), repeat=size):
                expected = max(
                    len(part)
                    for part in all_subsequences(values)
                    if all(a < b for a, b in zip(part, part[1:]))
                )
                self.assertEqual(dp.lis_length(values), expected)
                if values:
                    self.assertEqual(
                        dp.maximum_subarray(values),
                        max(
                            sum(values[i:j])
                            for i in range(size)
                            for j in range(i + 1, size + 1)
                        ),
                    )

    def test_coin_and_knapsack_against_enumeration(self):
        for coins in ([1, 3, 4], [2, 5], [], [2, 2, 3]):
            unique = sorted(set(coins))
            for amount in range(16):
                counts = [
                    count
                    for count in itertools.product(
                        *(range(amount // coin + 1) for coin in unique)
                    )
                    if sum(c * n for c, n in zip(unique, count)) == amount
                ]
                self.assertEqual(dp.coin_combinations(coins, amount), len(counts))
                self.assertEqual(
                    dp.minimum_coins(coins, amount), min(map(sum, counts), default=-1)
                )
        weights, values = [1, 3, 4], [-2, 5, 6]
        for capacity in range(13):
            for unlimited in (False, True):
                choices = [
                    range(capacity // weight + 1) if unlimited else range(2)
                    for weight in weights
                ]
                expected = max(
                    sum(count * value for count, value in zip(counts, values))
                    for counts in itertools.product(*choices)
                    if sum(count * weight for count, weight in zip(counts, weights))
                    <= capacity
                )
                self.assertEqual(
                    dp.knapsack(weights, values, capacity, unlimited=unlimited),
                    expected,
                )

    def test_signs_partition_and_counting(self):
        for size in range(6):
            for values in itertools.product(range(3), repeat=size):
                totals = [
                    sum(sign * value for sign, value in zip(signs, values))
                    for signs in itertools.product((-1, 1), repeat=size)
                ]
                for target in range(-sum(values) - 1, sum(values) + 2):
                    self.assertEqual(
                        dp.target_sum_ways(values, target), totals.count(target)
                    )
                self.assertEqual(dp.equal_partition(values), 0 in totals)
        running = 0
        for number in range(10001):
            running += str(number).count("1")
            self.assertEqual(dp.count_digit_one(number), running)
        for rows in range(1, 15):
            for columns in range(1, 15):
                self.assertEqual(
                    dp.grid_paths(rows, columns),
                    math.comb(rows + columns - 2, rows - 1),
                )
        for steps in range(20):
            self.assertEqual(
                dp.climb_stairs(steps),
                sum(math.comb(steps - twos, twos) for twos in range(steps // 2 + 1)),
            )


class TreeTests(unittest.TestCase):
    def test_all_small_bst_orders_and_deletions(self):
        for size in range(7):
            for ordering in itertools.permutations(range(size)):
                root = build_tree(ordering)
                for key in range(size):
                    before, after = bst_neighbors(root, key)
                    self.assertEqual(
                        before.key if before else None, key - 1 if key else None
                    )
                    self.assertEqual(
                        after.key if after else None,
                        key + 1 if key + 1 < size else None,
                    )
                for key in range(size + 1):
                    updated = bst_delete(build_tree(ordering), key)
                    self.assertEqual(
                        inorder(updated),
                        [value for value in range(size) if value != key],
                    )

    def test_lca_identity_absence_and_deep_tree(self):
        root = TreeNode(1, TreeNode(1), TreeNode(1))
        self.assertIs(lowest_common_ancestor(root, root.left, root.right), root)
        self.assertIs(lowest_common_ancestor(root, root.left, root.left), root.left)
        self.assertIsNone(lowest_common_ancestor(root, root.left, TreeNode(1)))
        chain = TreeNode(0)
        node = chain
        for key in range(1, 5000):
            node.right = TreeNode(key)
            node = node.right
        self.assertIs(lowest_common_ancestor(chain, chain, node), chain)


if __name__ == "__main__":
    unittest.main()
