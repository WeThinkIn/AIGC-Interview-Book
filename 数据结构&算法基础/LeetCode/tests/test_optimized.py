"""Check every additional Hot 100 implementation with the same independent oracles."""

from test_hot100 import BASE, PACKAGE, exercise, ROWS, STATS, check_values
from itertools import combinations_with_replacement
import hashlib
import runpy
import unittest
import json


def rows():
    if PACKAGE:
        return [
            {**q, "source_sha256": q["optimized_sha256"]}
            for q in ROWS.values()
            if q.get("optimized_sha256")
        ]
    return json.loads((BASE / "reports/python3_optimized.json").read_text())[
        "questions"
    ]


class ExtraImplementations(unittest.TestCase):
    def test_all_variants(self):
        details = {}
        for row in rows():
            n = int(row["question_id"])
            with self.subTest(number=n):
                self.assertNotEqual(ROWS[n]["source_sha256"], row["source_sha256"])
                exercise(self, n, dict(row, folder="optimized"))
                details[n] = STATS[n].copy()
        self.assertEqual(len(details), len(rows()))
        self.assertTrue({15, 41, 49, 54, 56, 148, 240} <= details.keys())
        from test_hot100 import solution_path

        def get(n):
            q = ROWS[n]
            p = (
                solution_path(n).with_name("alternative.py")
                if PACKAGE
                else BASE / "staged/optimized" / q["python_solution"]
            )
            self.assertEqual(
                hashlib.sha256(p.read_bytes()).hexdigest(), details[n]["source_sha256"]
            )
            from test_hot100 import ListNode, TreeNode

            return runpy.run_path(
                str(p),
                init_globals={
                    "ListNode": ListNode,
                    "TreeNode": TreeNode,
                    "Node": ListNode,
                },
            )["Solution"]()

        fn = get(15).threeSum
        for size in range(3, 9):
            for a in combinations_with_replacement(range(-3, 4), size):
                check_values(self, 15, fn, [list(a)])
                details[15]["generated"] += 1
        fn = get(240).searchMatrix
        for h in (1, 2, 3, 10):
            for w in (1, 2, 3, 12):
                for t in range(-1, h + w + 1):
                    check_values(
                        self,
                        240,
                        fn,
                        [[[i // 2 + j // 2 for j in range(w)] for i in range(h)], t],
                    )
                    details[240]["generated"] += 1
        from test_hot100 import linked, collect
        from test_pressure import skew

        self.assertEqual(get(15).threeSum([0] * 3000), [[0, 0, 0]])
        self.assertEqual(get(15).threeSum(list(range(1, 3001))), [])
        self.assertEqual(
            get(41).firstMissingPositive(list(range(100000, 0, -1))), 100001
        )
        self.assertEqual(get(84).largestRectangleArea([9] * 100000), 900000)
        self.assertEqual(
            get(84).largestRectangleArea(list(range(1, 10001))), 5000 * 5001
        )
        deep = skew(10000)
        self.assertTrue(get(98).isValidBST(deep))
        self.assertEqual(get(543).diameterOfBinaryTree(deep), 9999)
        self.assertEqual(get(124).maxPathSum(skew(30000, lambda i: 1)), 30000)
        ancestor = skew(100000)
        child = ancestor.right
        leaf = child
        while leaf.right:
            leaf = leaf.right
        self.assertIs(get(236).lowestCommonAncestor(ancestor, leaf, child), child)
        head, nodes = linked([i % 127 for i in range(50000)])
        self.assertEqual(
            collect(get(148).sortList(head)), sorted(nodes, key=lambda p: p.val)
        )
        self.assertEqual(get(76).minWindow("Z" * 99996 + "ABCX", "CAB"), "ABC")
        self.assertEqual(
            get(239).maxSlidingWindow(list(range(100000)), 2500),
            list(range(2499, 100000)),
        )
        for n, count in {
            15: 2,
            41: 1,
            84: 2,
            98: 1,
            543: 1,
            124: 1,
            236: 1,
            148: 1,
            76: 1,
            239: 1,
        }.items():
            details[n]["generated"] += count
        if not PACKAGE and __name__ == "__main__":
            (BASE / "reports/optimized_local.json").write_text(
                json.dumps(details, indent=2) + "\n"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
