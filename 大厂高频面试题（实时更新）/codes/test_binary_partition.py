"""Exhaustive small integer arrays compared with a merge-and-sort oracle."""

import unittest
from fractions import Fraction
from itertools import combinations_with_replacement, product

from binary_partition import median_sorted_arrays


class MedianTests(unittest.TestCase):
    def test_exhaustive_sorted_arrays(self) -> None:
        arrays = [
            values
            for count in range(6)
            for values in combinations_with_replacement(range(-2, 3), count)
        ]
        for first, second in product(arrays, repeat=2):
            merged = sorted(first + second)
            if not merged:
                with self.assertRaises(ValueError):
                    median_sorted_arrays(first, second)
                continue
            mid = len(merged) // 2
            expected = (
                merged[mid] if len(merged) % 2 else Fraction(merged[mid - 1] + merged[mid], 2)
            )
            self.assertEqual(median_sorted_arrays(first, second), expected)

    def test_arbitrary_precision(self) -> None:
        large = 10**1000
        self.assertEqual(median_sorted_arrays([large], [large + 1]), Fraction(2 * large + 1, 2))
        self.assertEqual(median_sorted_arrays([-large], [1, large]), 1)


if __name__ == "__main__":
    unittest.main()
