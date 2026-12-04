"""Use an array permutation oracle and compare identities, not node values."""

import unittest

from collections_algorithms import ListNode
from linked_reordering import reorder_list


class ReorderTests(unittest.TestCase):
    def test_identity_permutation_and_termination(self) -> None:
        for count in (*range(40), 10_000):
            nodes = [ListNode(index % 3) for index in range(count)]
            for first, second in zip(nodes, nodes[1:]):
                first.next = second
            expected = []
            left, right = 0, count - 1
            while left <= right:
                expected.append(nodes[left])
                if left < right:
                    expected.append(nodes[right])
                left += 1
                right -= 1
            current = nodes[0] if nodes else None
            self.assertIsNone(reorder_list(current))
            for node in expected:
                self.assertIs(current, node)
                current = current.next
            self.assertIsNone(current)
            self.assertEqual([node.value for node in nodes], [i % 3 for i in range(count)])


if __name__ == "__main__":
    unittest.main()
