import itertools
import unittest

import numpy as np

from image_difference import difference_box
from string_and_links import Node, intersection_node, longest_unique_substring


class StringImageLinkTests(unittest.TestCase):
    def test_windows_exhaustive_substring_oracle(self):
        for length in range(8):
            for values in itertools.product("ab中", repeat=length):
                text = "".join(values)
                best = ""
                for start in range(length):
                    for end in range(start + 1, length + 1):
                        piece = text[start:end]
                        if len(set(piece)) == len(piece) and len(piece) > len(best):
                            best = piece
                self.assertEqual(longest_unique_substring(text), best)

    def test_shared_identity_and_unchanged_links(self):
        for prefix_a, prefix_b, shared_length in itertools.product(range(5), repeat=3):
            shared = None
            for _ in range(shared_length):
                shared = Node(1, shared)
            first = second = shared
            for _ in range(prefix_a):
                first = Node(1, first)
            for _ in range(prefix_b):
                second = Node(1, second)
            saved = []
            for head in (first, second):
                while head is not None:
                    saved.append((head, head.next))
                    head = head.next
            self.assertIs(intersection_node(first, second), shared)
            for node, following in saved:
                self.assertIs(node.next, following)

    def test_pixel_scalar_oracle_and_unsigned_boundary(self):
        rng = np.random.default_rng(127)
        for shape in ((0, 3), (4, 5), (4, 5, 3), (4, 5, 4)):
            first = rng.integers(0, 256, size=shape, dtype=np.uint8)
            second = rng.integers(0, 256, size=shape, dtype=np.uint8)
            for threshold in (0, 100, 254, 255):
                coordinates = []
                for row in range(shape[0]):
                    for column in range(shape[1]):
                        a = np.atleast_1d(first[row, column]).tolist()
                        b = np.atleast_1d(second[row, column]).tolist()
                        if any(abs(x - y) > threshold for x, y in zip(a, b)):
                            coordinates.append((row, column))
                expected = None
                if coordinates:
                    rows, columns = zip(*coordinates)
                    expected = min(columns), min(rows), max(columns) + 1, max(rows) + 1
                self.assertEqual(difference_box(first, second, threshold), expected)
        self.assertEqual(
            difference_box(
                np.array([[0]], dtype=np.uint8), np.array([[255]], dtype=np.uint8), 200
            ),
            (0, 0, 1, 1),
        )


if __name__ == "__main__":
    unittest.main()
