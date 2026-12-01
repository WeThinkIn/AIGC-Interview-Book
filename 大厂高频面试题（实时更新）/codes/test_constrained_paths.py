import random
import unittest
from itertools import combinations, permutations, product

from constrained_paths import (
    count_divisible_pairs,
    max_weight_assignment,
    shortest_magic_path,
)


def layered_bellman_ford(n, ordinary, magic, limit, start, target):
    states = [(v, used, flag) for v in range(n) for used in range(limit + 1) for flag in (0, 1)]
    edges = []
    for u, v, weight in ordinary:
        for used in range(limit + 1):
            for flag in (0, 1):
                edges.append(((u, used, flag), (v, used, 0), weight))
    for u, v in magic:
        for used in range(limit):
            edges.append(((u, used, 0), (v, used + 1, 1), 0))
    distance = {(start, 0, 0): 0}
    for _ in range(len(states) - 1):
        changed = False
        for u, v, weight in edges:
            if u in distance and (v not in distance or distance[u] + weight < distance[v]):
                distance[v] = distance[u] + weight
                changed = True
        if not changed:
            break
    choices = [value for (vertex, _, _), value in distance.items() if vertex == target]
    return min(choices) if choices else None


class ConstrainedTests(unittest.TestCase):
    def test_pair_counts_exhaustive(self):
        for size in range(6):
            for values in product(range(-2, 3), repeat=size):
                for k in (1, 2, 3, 4, 9):
                    expected = sum(
                        (left + right) % k == 0 for left, right in combinations(values, 2)
                    )
                    self.assertEqual(count_divisible_pairs(iter(values), k), expected)
        for k in (0, -1, True):
            with self.assertRaises(ValueError):
                count_divisible_pairs([], k)

    def test_magic_paths_against_explicit_layered_graph(self):
        rng = random.Random(20261201)
        for _ in range(400):
            n = rng.randrange(1, 6)
            ordinary = [
                (rng.randrange(n), rng.randrange(n), rng.randrange(8))
                for _ in range(rng.randrange(13))
            ]
            magic = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(8))]
            limit, start, target = rng.randrange(4), rng.randrange(n), rng.randrange(n)
            self.assertEqual(
                shortest_magic_path(n, ordinary, magic, limit, start, target),
                layered_bellman_ford(n, ordinary, magic, limit, start, target),
            )
        self.assertIsNone(shortest_magic_path(3, [], [(0, 1), (1, 2)], 2, 0, 2))
        self.assertEqual(shortest_magic_path(3, [(1, 1, 0)], [(0, 1), (1, 2)], 2, 0, 2), 0)
        with self.assertRaises(ValueError):
            shortest_magic_path(2, [(0, 1, -1)], [], 0, 0, 1)

    def test_assignment_against_permutations(self):
        cases = [
            [[values[i * 3 + j] for j in range(3)] for i in range(3)]
            for values in product((-1, 1), repeat=9)
        ]
        rng = random.Random(20261202)
        for size in range(7):
            cases.extend(
                [[rng.randrange(-100, 101) for _ in range(size)] for _ in range(size)]
                for _ in range(25)
            )
        cases.append([[-(10**100), -(10**200)], [-(10**300), -(10**400)]])
        for weights in cases:
            size = len(weights)
            expected = max(
                sum(weights[i][p[i]] for i in range(size)) for p in permutations(range(size))
            )
            score, assignment = max_weight_assignment(weights)
            self.assertEqual(score, expected)
            self.assertEqual(sorted(assignment), list(range(size)))
            self.assertEqual(score, sum(weights[i][assignment[i]] for i in range(size)))


if __name__ == "__main__":
    unittest.main()
