"""Reference-oracle and identity checks, including exhaustive small inputs."""

from collections import Counter, deque
from itertools import combinations, product
import random
import unittest

from collections_algorithms import ListNode
from interview_algorithms import (
    count_islands, merge_sorted_arrays, min_window, quicksort, swap_pairs,
    three_sum, top_notes,
)


class AlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(20261201)

    def test_quicksort_against_builtin(self):
        cases = [[], [1], [2, 1], [3] * 12000, list(range(12000)),
                 list(range(12000, -1, -1))]
        cases.extend([self.rng.randrange(-20, 21) for _ in range(n)] for n in range(250))
        for values in cases:
            expected = sorted(values)
            self.assertIsNone(quicksort(values))
            self.assertEqual(values, expected)

    def test_merge_sorted_arrays_against_sorted(self):
        for m in range(20):
            for n in range(20):
                first = sorted(self.rng.randrange(-5, 6) for _ in range(m))
                second = sorted(self.rng.randrange(-5, 6) for _ in range(n))
                expected = sorted(first + second)
                saved = second.copy()
                first.extend([0] * n)
                self.assertIsNone(merge_sorted_arrays(first, m, second))
                self.assertEqual(first, expected)
                self.assertEqual(second, saved)

    def test_merge_invalid_contract_preserves_input(self):
        for count, second in [(True, [3]), (-1, [3]), (1, []), (3, [])]:
            first = [1, 0]
            with self.assertRaises(ValueError):
                merge_sorted_arrays(first, count, second)
            self.assertEqual(first, [1, 0])
        first = [1, 2]
        with self.assertRaises(ValueError):
            merge_sorted_arrays(first, 0, first)

    def test_swap_pairs_preserves_identities_and_is_involution(self):
        for length in range(151):
            nodes = [ListNode(i % 3) for i in range(length)]
            for a, b in zip(nodes, nodes[1:]):
                a.next = b
            head = nodes[0] if nodes else None
            swapped = swap_pairs(head)
            actual = []
            current = swapped
            while current is not None:
                self.assertLess(len(actual), length)
                actual.append(current)
                current = current.next
            expected = []
            for i in range(0, length, 2):
                expected.extend(reversed(nodes[i:i + 2]))
            self.assertEqual([id(node) for node in actual], [id(node) for node in expected])
            restored = swap_pairs(swapped)
            for node in nodes:
                self.assertIs(restored, node)
                restored = restored.next
            self.assertIsNone(restored)

    def test_three_sum_against_combinations(self):
        for length in range(7):
            for values in product(range(-2, 3), repeat=length):
                expected = sorted({tuple(sorted(triple)) for triple in combinations(values, 3)
                                   if sum(triple) == 0})
                self.assertEqual(three_sum(values), expected)

    def test_min_window_against_all_substrings(self):
        alphabet = "ab中"
        targets = ["", "a", "aa", "ab", "中a", "aab", "中中"]
        for length in range(7):
            for chars in product(alphabet, repeat=length):
                source = "".join(chars)
                for target in targets:
                    need = Counter(target)
                    expected = ""
                    if target:
                        for width in range(1, len(source) + 1):
                            matches = [source[start:start + width]
                                       for start in range(len(source) - width + 1)
                                       if not need - Counter(source[start:start + width])]
                            if matches:
                                expected = matches[0]
                                break
                    self.assertEqual(min_window(source, target), expected)

    def test_islands_against_bfs(self):
        for height, width in [(1, 1), (2, 3), (3, 3)]:
            for bits in product("01", repeat=height * width):
                grid = [list(bits[row * width:(row + 1) * width]) for row in range(height)]
                remaining = {(r, c) for r in range(height) for c in range(width)
                             if grid[r][c] == "1"}
                expected = 0
                while remaining:
                    expected += 1
                    queue = deque([remaining.pop()])
                    while queue:
                        r, c = queue.popleft()
                        for neighbor in [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]:
                            if neighbor in remaining:
                                remaining.remove(neighbor)
                                queue.append(neighbor)
                snapshot = [row.copy() for row in grid]
                self.assertEqual(count_islands(grid), expected)
                self.assertEqual(grid, snapshot)
        self.assertEqual(count_islands([]), 0)
        self.assertEqual(count_islands([[]]), 0)
        self.assertEqual(count_islands(["1" * 10000]), 1)
        for invalid in [["1", "11"], [[1]], ["2"]]:
            with self.assertRaises(ValueError):
                count_islands(invalid)

    def test_top_notes_against_stable_sort_then_dedup(self):
        for length in range(100):
            rows = [{"note_id": str(self.rng.randrange(12)), "likes": self.rng.randrange(10),
                     "saves": self.rng.randrange(5)} for _ in range(length)]
            ranked = sorted(rows, key=lambda row: -(row["likes"] + 2 * row["saves"]))
            unique = {}
            for row in ranked:
                unique.setdefault(row["note_id"], row)
            for n in (0, 1, 3, 15):
                actual = top_notes(iter(rows), n, {"likes": 1, "saves": 2})
                expected = list(unique.values())[:n]
                self.assertEqual([id(row) for row in actual], [id(row) for row in expected])
        rows = [{"note_id": "a", "likes": 4}, {"note_id": "a", "likes": 3},
                {"note_id": "b", "likes": 2}]
        self.assertEqual([r["note_id"] for r in top_notes(rows, 2, {"likes": 1})], ["a", "b"])

    def test_top_notes_rejects_invalid_numeric_data(self):
        for value in (-1, True, float("nan"), float("inf"), "1", 10 ** 1000):
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaises(ValueError):
                    top_notes([{"note_id": "a", "likes": value}], 1, {"likes": 1})
                with self.assertRaises(ValueError):
                    top_notes([], 1, {"likes": value})
        with self.assertRaises(ValueError):
            top_notes([{"note_id": "a", "likes": 1e308}], 1, {"likes": 2})
        for n in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                top_notes([], n, {"likes": 1})


if __name__ == "__main__":
    unittest.main()
