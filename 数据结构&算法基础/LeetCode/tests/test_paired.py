"""Re-run oracles against the numbered problem's own CN template and example inputs."""

import sys, unittest
from pathlib import Path

from local_batch import Batch
from test_hot100 import TreeNode, ListNode
import test_lcr_a, test_lcr_b, test_lcr_d, test_lcr_e, test_lcr_f, test_fallback

MODULES = {
    m.__name__[5:]: m
    for m in [test_lcr_a, test_lcr_b, test_lcr_d, test_lcr_e, test_lcr_f, test_fallback]
}
BATCH = Batch("paired", dict(TreeNode=TreeNode, ListNode=ListNode))
MATCH = {
    110: ["LCR 176", "lcr_e"],
    113: ["LCR 153", "lcr_b"],
    115: ["LCR 097", "lcr_f"],
    120: ["LCR 100", "lcr_f"],
    125: ["LCR 018", "lcr_d"],
    127: ["LCR 108", "lcr_f"],
    129: ["LCR 049", "lcr_e"],
    132: ["LCR 094", "lcr_f"],
    137: ["LCR 004", "lcr_a"],
    143: ["LCR 026", "lcr_d"],
    150: ["LCR 036", "lcr_d"],
    151: ["LCR 181", "lcr_b"],
    154: ["LCR 128", "lcr_b"],
    167: ["LCR 006", "lcr_d"],
    191: ["LCR 133", "lcr_b"],
    209: ["LCR 008", "lcr_d"],
    210: ["LCR 113", "lcr_f"],
    213: ["LCR 090", "lcr_a"],
    220: ["LCR 057", "lcr_a"],
    233: ["LCR 162", "lcr_b"],
    242: ["LCR 032", "lcr_d"],
    264: ["LCR 168", "lcr_f"],
    304: ["LCR 013", "lcr_d"],
    318: ["LCR 005", "lcr_a"],
    329: ["LCR 112", "lcr_f"],
    338: ["LCR 003", "lcr_d"],
    343: ["LCR 131", "lcr_b"],
    373: ["LCR 061", "lcr_a"],
    377: ["LCR 104", "lcr_f"],
    399: ["LCR 111", "lcr_f"],
    400: ["LCR 163", "lcr_b"],
    421: ["LCR 067", "lcr_e"],
    445: ["LCR 025", "lcr_d"],
    494: ["LCR 102", "lcr_f"],
    513: ["LCR 045", "lcr_e"],
    515: ["LCR 044", "lcr_e"],
    525: ["LCR 011", "lcr_d"],
    538: ["LCR 054", "lcr_e"],
    539: ["LCR 035", "lcr_d"],
    540: ["LCR 070", "lcr_e"],
    542: ["LCR 107", "fallback"],
    547: ["LCR 116", "lcr_f"],
    567: ["LCR 014", "lcr_a"],
    647: ["LCR 020", "lcr_d"],
    648: ["LCR 063", "lcr_e"],
    653: ["LCR 056", "lcr_e"],
    676: ["LCR 064", "lcr_e"],
    677: ["LCR 066", "lcr_e"],
    680: ["LCR 019", "lcr_d"],
    684: ["LCR 118", "lcr_f"],
    695: ["LCR 105", "lcr_f"],
    703: ["LCR 059", "lcr_e"],
    713: ["LCR 009", "lcr_d"],
    724: ["LCR 012", "lcr_d"],
    729: ["LCR 058", "lcr_a"],
    735: ["LCR 037", "lcr_d"],
    746: ["LCR 088", "lcr_a"],
    752: ["LCR 109", "lcr_f"],
    785: ["LCR 106", "lcr_f"],
    797: ["LCR 110", "lcr_f"],
    814: ["LCR 047", "lcr_e"],
    820: ["LCR 065", "lcr_e"],
    839: ["LCR 117", "lcr_f"],
    852: ["LCR 069", "lcr_a"],
    873: ["LCR 093", "lcr_a"],
    875: ["LCR 073", "lcr_a"],
    897: ["LCR 052", "lcr_e"],
    926: ["LCR 092", "lcr_f"],
    933: ["LCR 042", "lcr_d"],
    946: ["LCR 148", "lcr_b"],
    953: ["LCR 034", "lcr_d"],
    1038: ["LCR 054", "lcr_e"],
    1122: ["LCR 075", "lcr_e"],
}


def check(t, n, fn, args, expected, public):
    source, scope = MATCH[n]
    if n == 167:
        i, j = fn(*args)
        t.assertTrue(1 <= i < j <= len(args[0]))
        t.assertEqual(args[0][i - 1] + args[0][j - 1], args[1])
        if public:
            t.assertEqual([i, j], expected)
    elif n == 242:
        t.assertEqual(fn(*args), sorted(args[0]) == sorted(args[1]))
    else:
        MODULES[scope].check(t, source, fn, args, expected, public)


def generate(n):
    source, scope = MATCH[n]
    yield from MODULES[scope].generate(source)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        110,
        113,
        115,
        120,
        125,
        127,
        129,
        132,
        137,
        143,
        150,
        151,
        154,
        167,
        191,
        209,
        210,
        213,
        220,
        233,
        242,
        264,
        304,
        318,
        329,
        338,
        343,
        373,
        377,
        399,
        400,
        421,
        445,
        494,
        513,
        515,
        525,
        538,
        539,
        540,
        542,
        547,
        567,
        647,
        648,
        653,
        676,
        677,
        680,
        684,
        695,
        703,
        713,
        724,
        729,
        735,
        746,
        752,
        785,
        797,
        814,
        820,
        839,
        852,
        873,
        875,
        897,
        926,
        933,
        946,
        953,
        1038,
        1122,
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
