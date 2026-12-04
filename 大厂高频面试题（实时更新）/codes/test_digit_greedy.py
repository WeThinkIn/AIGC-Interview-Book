"""Exhaustive oracle checks plus boundary cases for digit_greedy."""

import random
import unittest

from digit_greedy import largest_allowed_below


class DigitGreedyTests(unittest.TestCase):
    def test_question_example(self) -> None:
        self.assertEqual(largest_allowed_below(23121, {2, 4, 9}), 22999)

    def test_all_digit_sets_against_small_oracle(self) -> None:
        for mask in range(1 << 10):
            digits = {digit for digit in range(10) if mask & (1 << digit)}
            expected = None
            for bound in range(301):
                candidate = bound - 1
                if candidate >= 0 and all(int(c) in digits for c in str(candidate)):
                    expected = candidate
                self.assertEqual(
                    largest_allowed_below(bound, digits),
                    expected,
                    (bound, digits),
                )

    def test_random_larger_bounds(self) -> None:
        rng = random.Random(20261130)
        for _ in range(250):
            digits = {digit for digit in range(10) if rng.randrange(2)}
            bound = rng.randrange(1, 50000)
            expected = next(
                (
                    candidate
                    for candidate in range(bound - 1, -1, -1)
                    if all(int(c) in digits for c in str(candidate))
                ),
                None,
            )
            self.assertEqual(largest_allowed_below(bound, digits), expected)

    def test_backtracking_zero_and_strict_bound(self) -> None:
        cases = [
            (222, {2}, 22),
            (100, {0, 1}, 11),
            (101, {0, 1}, 100),
            (1, {0}, 0),
            (1, {1}, None),
            (0, {0, 1}, None),
            (-1, {9}, None),
            (999, {9}, 99),
            (1200, {0, 1, 2}, 1122),
        ]
        for bound, digits, expected in cases:
            self.assertEqual(largest_allowed_below(bound, digits), expected)

    def test_duplicates_and_invalid_input(self) -> None:
        self.assertEqual(largest_allowed_below(23121, [9, 2, 4, 2]), 22999)
        self.assertIsNone(largest_allowed_below(123, []))
        for invalid in ({10}, {-1}, {True}, {1.0}):
            with self.assertRaises(ValueError):
                largest_allowed_below(100, invalid)
        with self.assertRaises(TypeError):
            largest_allowed_below(10.0, {1})


if __name__ == "__main__":
    unittest.main()
