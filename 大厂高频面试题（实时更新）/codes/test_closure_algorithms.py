import io
import itertools
import math
import unittest
from collections import Counter

from closure_algorithms import (
    maximum_subarray,
    product_except_self,
    reconstruct_tree,
    three_sum_closest,
    tic_tac_toe_status,
    top_ngrams,
    traverse,
)


class AlgorithmChecks(unittest.TestCase):
    def test_maximum_subarray_exhaustive(self):
        with self.assertRaises(ValueError):
            maximum_subarray([])
        for size in range(1, 7):
            for values in itertools.product(range(-2, 3), repeat=size):
                candidates = [
                    (sum(values[left:right + 1]), left, right)
                    for left in range(size)
                    for right in range(left, size)
                ]
                total, left, right = min(candidates, key=lambda item: (-item[0], item[2], item[1]))
                self.assertEqual(maximum_subarray(values), (left, right, total))

    def test_three_sum_against_enumeration(self):
        for size in range(3, 7):
            for values in itertools.product(range(-2, 3), repeat=size):
                for target in (-3, 0, 4):
                    expected = min(
                        (sum(t) for t in itertools.combinations(values, 3)),
                        key=lambda value: (abs(value - target), value),
                    )
                    actual, triple = three_sum_closest(values, target)
                    self.assertEqual(actual, expected)
                    self.assertEqual(sum(triple), actual)
                    self.assertFalse(Counter(triple) - Counter(values))
        with self.assertRaises(ValueError):
            three_sum_closest([1, 2])

    def test_product_with_zeros_and_negatives(self):
        for size in range(7):
            for values in itertools.product((-2, 0, 1, 3), repeat=size):
                expected = [
                    math.prod(value for j, value in enumerate(values) if j != index)
                    for index in range(size)
                ]
                self.assertEqual(product_except_self(values), expected)

    def test_reconstruction_against_partition_oracle(self):
        def oracle(pre, ino):
            if not pre:
                return None
            middle = ino.index(pre[0])
            if set(pre[1:middle + 1]) != set(ino[:middle]):
                raise ValueError
            return (
                pre[0],
                oracle(pre[1:middle + 1], ino[:middle]),
                oracle(pre[middle + 1:], ino[middle + 1:]),
            )

        def shape(node):
            return None if node is None else (node.key, shape(node.left), shape(node.right))

        for size in range(6):
            # Relabeling by preorder rank covers every relative unique-key arrangement.
            pre = tuple(range(size))
            for ino in itertools.permutations(pre):
                try:
                    expected = oracle(pre, ino)
                except ValueError:
                    with self.assertRaises(ValueError):
                        reconstruct_tree(pre, ino)
                else:
                    self.assertEqual(shape(reconstruct_tree(pre, ino)), expected)
        for pre, ino in (([1], []), ([1, 1], [1, 1]), ([1, 2], [1, 3])):
            with self.assertRaises(ValueError):
                reconstruct_tree(pre, ino)
        size = 5000
        root = reconstruct_tree(list(range(size)), list(range(size)))
        for expected in range(size):
            self.assertEqual(root.key, expected)
            self.assertIsNone(root.left)
            root = root.right
        self.assertIsNone(root)

    def test_every_tic_tac_toe_position(self):
        reachable = {}

        def walk(cells, player):
            if cells in reachable:
                return
            rows = [cells[i:i + 3] for i in (0, 3, 6)]
            lines = rows + [cells[i::3] for i in range(3)] + [cells[0::4], cells[2:7:2]]
            winner = "X" if "XXX" in lines else "O" if "OOO" in lines else None
            status = winner + " wins" if winner else "draw" if "." not in cells else player + " to move"
            reachable[cells] = status
            if winner or "." not in cells:
                return
            for index, symbol in enumerate(cells):
                if symbol == ".":
                    walk(cells[:index] + player + cells[index + 1:], "O" if player == "X" else "X")

        walk("." * 9, "X")
        self.assertEqual(len(reachable), 5478)
        for cells_tuple in itertools.product("XO.", repeat=9):
            cells = "".join(cells_tuple)
            rows = [cells[i:i + 3] for i in (0, 3, 6)]
            if cells in reachable:
                self.assertEqual(tic_tac_toe_status(rows), reachable[cells])
            else:
                with self.assertRaises(ValueError):
                    tic_tac_toe_status(rows)

    def test_streaming_ngrams_block_boundaries(self):
        for text in ("", "aaaaa", "中文\n中文数据", "abcabcab", "🙂x🙂x"):
            for width in range(1, 9):
                expected = Counter(text[i:i + width] for i in range(len(text) - width + 1))
                ranked = sorted(expected.items(), key=lambda pair: (-pair[1], pair[0]))
                for block in (1, 2, 3, 7):
                    for k in (0, 1, 3, 100):
                        self.assertEqual(top_ngrams(io.StringIO(text), width, k, block), ranked[:k])
        for width, k, block in ((0, 1, 1), (1, -1, 1), (1, 1, 0), (True, 1, 1)):
            with self.assertRaises(ValueError):
                top_ngrams(io.StringIO("abc"), width, k, block)

    def test_graph_cycles_and_components(self):
        graph = {0: [1, 2], 1: [0, 3], 2: [3], 3: [3], 99: []}
        self.assertEqual(traverse(graph, 0), [0, 1, 2, 3])
        self.assertEqual(set(traverse(graph, 0, breadth=False)), {0, 1, 2, 3})
        self.assertEqual(traverse(graph, 99), [99])


if __name__ == "__main__":
    unittest.main()
