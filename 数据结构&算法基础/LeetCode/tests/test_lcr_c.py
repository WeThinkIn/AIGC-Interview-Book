"""Repeat equivalent-problem oracles on the LCR-specific template and input examples."""

import sys, unittest
from pathlib import Path

from local_batch import Batch
import test_hot100 as hot
import test_core as core

BATCH = Batch("lcr_c", dict(TreeNode=hot.TreeNode, ListNode=hot.ListNode))
PAIRS = {
    "LCR 002": 67,
    "LCR 007": 15,
    "LCR 010": 560,
    "LCR 016": 3,
    "LCR 017": 76,
    "LCR 021": 19,
    "LCR 024": 206,
    "LCR 031": 146,
    "LCR 038": 739,
    "LCR 040": 85,
    "LCR 046": 199,
    "LCR 050": 437,
    "LCR 051": 124,
    "LCR 060": 347,
    "LCR 062": 208,
    "LCR 068": 35,
    "LCR 072": 69,
    "LCR 076": 215,
    "LCR 077": 148,
    "LCR 078": 23,
    "LCR 082": 40,
    "LCR 083": 46,
    "LCR 084": 47,
    "LCR 085": 22,
    "LCR 086": 131,
    "LCR 089": 198,
    "LCR 095": 1143,
    "LCR 096": 97,
    "LCR 098": 62,
    "LCR 099": 64,
    "LCR 101": 416,
    "LCR 119": 128,
    "LCR 134": 50,
    "LCR 147": 155,
}


def check(t, n, fn, args, expected, public):
    m = PAIRS[n]
    if m in hot.SPECIAL:
        hot.check_design(t, m, fn, args)
    elif m in hot.LINKED:
        hot.check_list(t, m, fn, args)
    elif m in hot.TREES:
        hot.check_tree(t, m, fn, args)
    elif m in hot.ROWS:
        hot.check_values(t, m, fn, args)
    else:
        core.check(t, m, fn, args, expected, public)


def generate(n):
    m = PAIRS[n]
    for args in hot.generated(m) if m in hot.ROWS else core.generate(m):
        if m == 85:
            args = [["".join(r) for r in args[0]]]
        yield args
    if m == 85:
        yield [[]]


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        "LCR 002",
        "LCR 007",
        "LCR 010",
        "LCR 016",
        "LCR 017",
        "LCR 021",
        "LCR 024",
        "LCR 031",
        "LCR 038",
        "LCR 040",
        "LCR 046",
        "LCR 050",
        "LCR 051",
        "LCR 060",
        "LCR 062",
        "LCR 068",
        "LCR 072",
        "LCR 076",
        "LCR 077",
        "LCR 078",
        "LCR 082",
        "LCR 083",
        "LCR 084",
        "LCR 085",
        "LCR 086",
        "LCR 089",
        "LCR 095",
        "LCR 096",
        "LCR 098",
        "LCR 099",
        "LCR 101",
        "LCR 119",
        "LCR 134",
        "LCR 147",
    ]
)
for key in sorted(required):
    setattr(
        CandidateTests,
        "test_" + str(key).replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )

if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
