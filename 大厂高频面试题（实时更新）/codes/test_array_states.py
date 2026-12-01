"""Brute-force interval, window and stable-sort oracles."""

import random
import unittest
from collections import Counter
from itertools import product

from array_states import (
    count_subarrays_sum_k,
    lowest_valid_prices,
    max_product_subarray,
    sliding_window_max,
    two_sum,
)


class ArrayStateTests(unittest.TestCase):
    def test_two_sum_against_index_pairs(self) -> None:
        for size in range(6):
            for values in product(range(-2, 3), repeat=size):
                for target in range(-4, 5):
                    pairs = [
                        (i, j)
                        for j in range(size)
                        for i in range(j)
                        if values[i] + values[j] == target
                    ]
                    self.assertEqual(two_sum(values, target), pairs[0] if pairs else None)

    def test_all_small_products_and_prefix_counts(self) -> None:
        for size in range(7):
            for values in product(range(-2, 3), repeat=size):
                products = []
                totals: Counter[int] = Counter()
                for left in range(size):
                    running_sum, running_product = 0, 1
                    for right in range(left, size):
                        running_sum += values[right]
                        running_product *= values[right]
                        totals[running_sum] += 1
                        products.append(running_product)
                if products:
                    self.assertEqual(max_product_subarray(values), max(products))
                else:
                    with self.assertRaises(ValueError):
                        max_product_subarray(values)
                for target in range(-4, 5):
                    self.assertEqual(
                        count_subarrays_sum_k(iter(values), target), totals[target]
                    )

    def test_window_against_direct_maximum(self) -> None:
        for size in range(1, 8):
            for values in product(range(-1, 2), repeat=size):
                for width in range(1, size + 1):
                    expected = [max(values[i : i + width]) for i in range(size - width + 1)]
                    self.assertEqual(sliding_window_max(values, width), expected)
        for values, width in [([], 1), ([1], 0), ([1], 2), ([1], True), ([1], 1.0)]:
            with self.assertRaises(ValueError):
                sliding_window_max(values, width)

    def test_prices_against_stable_sort(self) -> None:
        rng = random.Random(20261201)
        for _ in range(500):
            records = [
                (rng.randrange(-3, 5), rng.randrange(3), rng.randrange(3))
                for _ in range(rng.randrange(40))
            ]
            expected = sorted((row for row in records if row[1] and row[2]), key=lambda r: r[0])
            for limit in (0, 1, 4, 50):
                self.assertEqual(lowest_valid_prices(iter(records), limit), expected[:limit])
        for limit in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                lowest_valid_prices([], limit)


if __name__ == "__main__":
    unittest.main()
