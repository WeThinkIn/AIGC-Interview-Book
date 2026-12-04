"""Independent oracles and structural invariants for reference algorithms."""

from collections import Counter, OrderedDict
import random
import unittest

from collections_algorithms import (
    LRUCache,
    ListNode,
    TreeNode,
    intersect_events,
    intersect_sorted,
    is_substructure,
    merge_intervals,
    reverse_list,
)


class CollectionsTests(unittest.TestCase):
    def test_lru_against_ordered_dictionary(self) -> None:
        rng = random.Random(20261130)
        for capacity in (0, 1, 2, 8):
            cache = LRUCache(capacity)
            oracle: OrderedDict[int, int] = OrderedDict()
            for _ in range(2000):
                key = rng.randrange(12)
                if rng.randrange(2):
                    value = rng.randrange(-100, 100)
                    cache.put(key, value)
                    if capacity:
                        oracle[key] = value
                        oracle.move_to_end(key)
                        if len(oracle) > capacity:
                            oracle.popitem(last=False)
                else:
                    expected = oracle.get(key)
                    if key in oracle:
                        oracle.move_to_end(key)
                    self.assertEqual(cache.get(key), expected)
                # Check links, ordering, absence of detached/cyclic nodes.
                root = cache._root
                node = root.following
                keys = []
                while node is not root:
                    self.assertIsNotNone(node)
                    self.assertIs(node.previous.following, node)
                    self.assertIs(node.following.previous, node)
                    keys.append(node.key)
                    self.assertLessEqual(len(keys), capacity)
                    node = node.following
                self.assertEqual(keys, list(oracle))
                self.assertEqual(set(keys), set(cache._entries))

    def test_lru_invalid_capacity(self) -> None:
        for capacity in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                LRUCache(capacity)

    def test_reverse_preserves_node_identity(self) -> None:
        for count in (0, 1, 2, 9, 3000):
            nodes = [ListNode(i) for i in range(count)]
            for left, right in zip(nodes, nodes[1:]):
                left.next = right
            head = reverse_list(nodes[0] if nodes else None)
            for expected in reversed(nodes):
                self.assertIs(head, expected)
                head = head.next
            self.assertIsNone(head)

    def test_sorted_intersection_oracles(self) -> None:
        rng = random.Random(12)
        for _ in range(500):
            left = sorted(rng.choices(range(-8, 9), k=rng.randrange(50)))
            right = sorted(rng.choices(range(-8, 9), k=rng.randrange(50)))
            self.assertEqual(intersect_sorted(left, right), sorted(set(left) & set(right)))
            expected = sorted((Counter(left) & Counter(right)).elements())
            self.assertEqual(intersect_sorted(left, right, unique=False), expected)

    def test_unordered_cross_batch_intersection(self) -> None:
        events = [("A", 7), ("B", 2), ("A", 3), ("B", 7), ("A", 7), ("B", 7)]
        self.assertEqual(list(intersect_events(events)), [7])
        with self.assertRaises(ValueError):
            list(intersect_events([("unknown", 1)]))

    def test_unordered_intersection_oracle(self) -> None:
        rng = random.Random(13)
        for _ in range(100):
            events = [(rng.choice("AB"), rng.randrange(50)) for _ in range(300)]
            result = list(intersect_events(events))
            left = {value for side, value in events if side == "A"}
            right = {value for side, value in events if side == "B"}
            self.assertEqual(set(result), left & right)
            self.assertEqual(len(result), len(set(result)))

    def test_substructure_shapes_and_empty_pattern(self) -> None:
        tree = TreeNode(1, TreeNode(2, TreeNode(3)), TreeNode(2))
        self.assertTrue(is_substructure(tree, TreeNode(2, TreeNode(3))))
        self.assertTrue(is_substructure(tree, TreeNode(2)))
        self.assertFalse(is_substructure(tree, TreeNode(2, right=TreeNode(3))))
        self.assertFalse(is_substructure(tree, None))
        self.assertFalse(is_substructure(None, TreeNode(1)))

    def test_substructure_deep_chain(self) -> None:
        tree = TreeNode(3000)
        for value in range(2999, -1, -1):
            tree = TreeNode(value, tree)
        self.assertTrue(is_substructure(tree, TreeNode(2999, TreeNode(3000))))

    def test_merge_intervals_geometry_and_input_preservation(self) -> None:
        rng = random.Random(14)
        for _ in range(300):
            intervals = [
                tuple(sorted((rng.randrange(-10, 11), rng.randrange(-10, 11))))
                for _ in range(rng.randrange(20))
            ]
            original = intervals.copy()
            merged = merge_intervals(intervals)
            # Half-integer probes detect accidental merging across integer gaps.
            for point in range(-21, 22):
                before = any(2 * start <= point <= 2 * end for start, end in intervals)
                after = any(2 * start <= point <= 2 * end for start, end in merged)
                self.assertEqual(before, after)
            self.assertTrue(all(a[1] < b[0] for a, b in zip(merged, merged[1:])))
            self.assertEqual(intervals, original)
        self.assertEqual(merge_intervals([(1, 2), (2, 3)]), [(1, 3)])
        with self.assertRaises(ValueError):
            merge_intervals([(3, 1)])


if __name__ == "__main__":
    unittest.main()
