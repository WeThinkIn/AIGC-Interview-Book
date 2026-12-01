import itertools
import unittest

from best_interval import best_interval


class IntervalTests(unittest.TestCase):
    def test_exhaustive_intervals(self):
        for length in range(9):
            for letters in itertools.product("ab", repeat=length):
                text = "".join(letters)
                expected = (0, -1, 0)
                candidates = []
                for right in range(length):
                    for left in range(right + 1):
                        score = sum(1 if c == "a" else -1 for c in text[left:right + 1])
                        candidates.append((score, -right, -left))
                if candidates:
                    score, negative_right, negative_left = max(candidates)
                    expected = (-negative_left, -negative_right, score)
                self.assertEqual(best_interval(text, {"a"}), expected, text)

    def test_unicode_and_empty(self):
        self.assertEqual(best_interval("好坏好好", {"好"}), (0, 3, 2))
        self.assertEqual(best_interval("坏坏", {"好"}), (0, 0, -1))
        self.assertEqual(best_interval("", set()), (0, -1, 0))


if __name__ == "__main__":
    unittest.main()
