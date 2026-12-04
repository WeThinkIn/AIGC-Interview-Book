"""Independent exhaustive oracles for ambiguous order and scheduling cases."""

import random
import unittest
from collections import deque
from itertools import combinations, product

from collections_algorithms import TreeNode
from sequence_planning import (
    build_forest,
    count_xor_triangles,
    judge_structure,
    longest_increasing_edge_chain,
    max_task_value,
    min_conveyor_reversals,
    stack_output_possible,
    top_k_largest,
    zigzag_level_order,
)


def stack_outputs(source):
    result = set()
    todo = [(0, (), "")]
    while todo:
        index, stack, output = todo.pop()
        if index == len(source) and not stack:
            result.add(output)
        if index < len(source):
            todo.append((index + 1, stack + (source[index],), output))
        if stack:
            todo.append((index, stack[:-1], output + stack[-1]))
    return result


def conveyor_oracle(values, direction):
    if not values:
        return 0
    todo = deque([(0 if direction == 1 else len(values) - 1, direction, 0, 0)])
    distances = {}
    best = None
    while todo:
        position, direction, mask, cost = todo.popleft()
        if values[position] <= mask.bit_count():
            mask |= 1 << position
        if mask.bit_count() == len(values):
            best = cost if best is None else min(best, cost)
            continue
        state = position, direction, mask
        if distances.get(state, float("inf")) <= cost:
            continue
        distances[state] = cost
        following = position + direction
        if 0 <= following < len(values):
            todo.appendleft((following, direction, mask, cost))
        todo.append((position, -direction, mask, cost + 1))
    return best


class PlanningTests(unittest.TestCase):
    def test_stack_with_duplicates_exhaustive(self):
        self.assertTrue(stack_output_possible("abac", "acba"))
        self.assertEqual(judge_structure("abac", "acba"), "stack")
        for size in range(7):
            strings = ["".join(chars) for chars in product("ab", repeat=size)]
            for source in strings:
                possible = stack_outputs(source)
                for target in strings:
                    self.assertEqual(
                        stack_output_possible(source, target),
                        target in possible,
                        (source, target),
                    )
        for source in ("abc", "abcd", "abcde"):
            possible = stack_outputs(source)
            for target in product(source, repeat=len(source)):
                target = "".join(target)
                self.assertEqual(stack_output_possible(source, target), target in possible)
        self.assertEqual(judge_structure("", ""), "both")
        self.assertEqual(judge_structure("a", ""), "neither")

    def test_xor_triangles_against_cubic_enumeration(self):
        for limit in range(31):
            expected = sum(
                a ^ b ^ c == 0 and a + b > c
                for a in range(1, limit + 1)
                for b in range(a, limit + 1)
                for c in range(b, limit + 1)
            )
            self.assertEqual(count_xor_triangles(limit), expected)

    def test_weighted_intervals_against_all_subsets(self):
        rng = random.Random(20261201)
        for _ in range(300):
            tasks = [
                (start, start + rng.randrange(1, 5), rng.randrange(-5, 11))
                for start in [rng.randrange(8) for _ in range(rng.randrange(10))]
            ]
            best = 0
            for mask in range(1 << len(tasks)):
                chosen = [task for i, task in enumerate(tasks) if mask & (1 << i)]
                if all(
                    e1 <= s2 or e2 <= s1 for (s1, e1, _), (s2, e2, _) in combinations(chosen, 2)
                ):
                    best = max(best, sum(value for _, _, value in chosen))
            self.assertEqual(max_task_value(tasks), best)
        for invalid in [[(1, 1, 5)], [(2, 1, 5)]]:
            with self.assertRaises(ValueError):
                max_task_value(invalid)

    def test_edge_chain_against_subsequence_enumeration(self):
        rng = random.Random(20261202)
        for _ in range(300):
            edges = [
                (rng.randrange(3), rng.randrange(3), rng.randrange(-2, 4))
                for _ in range(rng.randrange(10))
            ]
            expected = 0
            for mask in range(1 << len(edges)):
                chosen = [edge for i, edge in enumerate(edges) if mask & (1 << i)]
                if all(
                    left[1] == right[0] and left[2] < right[2]
                    for left, right in zip(chosen, chosen[1:])
                ):
                    expected = max(expected, len(chosen))
            self.assertEqual(longest_increasing_edge_chain(edges), expected)
        self.assertEqual(longest_increasing_edge_chain([(1, 1, 2), (1, 1, 2)]), 1)

    def test_conveyor_against_arbitrary_reversal_search(self):
        for size in range(5):
            for values in product(range(size + 1), repeat=size):
                for direction in (1, -1):
                    self.assertEqual(
                        min_conveyor_reversals(values, direction),
                        conveyor_oracle(values, direction),
                        (values, direction),
                    )

    def test_topk_against_sorted_stream(self):
        rng = random.Random(20261201)
        for size in range(100):
            values = [rng.randrange(-10, 11) for _ in range(size)]
            for k in (0, 1, 7, 100):
                self.assertEqual(
                    top_k_largest(iter(values), k), sorted(values, reverse=True)[:k]
                )

    def test_forest_contract_and_deep_chain(self):
        items = [{"id": "b", "parent_id": "a"}, {"id": "a"}, {"id": "c", "parent_id": "a"}]
        saved = [row.copy() for row in items]
        roots = build_forest(iter(items))
        self.assertEqual([node["id"] for node in roots], ["a"])
        self.assertEqual([node["id"] for node in roots[0]["children"]], ["b", "c"])
        self.assertEqual(items, saved)
        for bad in (
            [{"id": 1}, {"id": 1}],
            [{"id": 1, "parent_id": 1}],
            [{"id": 1, "parent_id": 2}, {"id": 2, "parent_id": 1}],
            [{"id": 1, "parent_id": 7}],
            [{"id": None}],
        ):
            with self.assertRaises(ValueError):
                build_forest(bad)
        self.assertEqual(
            build_forest([{"id": 1, "parent_id": 7}], orphan_as_root=True)[0]["id"], 1
        )
        tree = build_forest({"id": i, "parent_id": i - 1 if i else None} for i in range(10000))[
            0
        ]
        for expected in range(10000):
            self.assertEqual(tree["id"], expected)
            if expected != 9999:
                tree = tree["children"][0]

    def test_zigzag_values_and_shape(self):
        root = TreeNode(
            1, TreeNode(2, TreeNode(4), TreeNode(5)), TreeNode(3, None, TreeNode(6))
        )
        self.assertEqual(zigzag_level_order(root), [[1], [3, 2], [4, 5, 6]])
        self.assertEqual(zigzag_level_order(None), [])


if __name__ == "__main__":
    unittest.main()
