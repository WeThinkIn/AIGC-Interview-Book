"""两种实现接受同一组测试，递归教学版只演示短链表。"""

import runpy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_python3_pilot as pilot


class AlternativeTests(pilot.PilotTests):
    alternative = True

    def test_keep_grid(self):
        grid = [list("110"), list("010"), list("101")]
        self.assertEqual(self.implementation(200)().numIslands(grid), 3)
        self.assertEqual(grid, [list("110"), list("010"), list("101")])

    def test_short_recursive_example(self):
        if (pilot.ROOT / "problems").is_dir():
            (path,) = (pilot.ROOT / "problems").glob("0206-*/recursive.py")
        else:
            path = pilot.ROOT / "staged/alternatives/206-recursive.py"
        solve = runpy.run_path(str(path))["Solution"]().reverseList
        self.assertIsNone(solve(None))
        a, b = pilot.ListNode(0), pilot.ListNode(0)
        a.next = b
        self.assertIs(solve(a), b)
        self.assertIs(b.next, a)
        self.assertIsNone(a.next)


if __name__ == "__main__":
    unittest.main(verbosity=2)
