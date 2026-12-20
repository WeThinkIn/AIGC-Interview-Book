"""Use the original problem's independent oracle with a second implementation."""

import sys, unittest
from pathlib import Path

from local_batch import Batch
from test_hot100 import TreeNode, ListNode
import test_core, test_second, test_paired, test_structures, test_third, test_fourth, test_fifth, test_sixth, test_objects

BATCH = Batch(
    "variants", dict(TreeNode=TreeNode, ListNode=ListNode, Node=test_structures.Node)
)


def module(n):
    if n in (
        6,
        26,
        93,
        97,
    ):
        return test_core
    if n in (
        116,
        380,
        430,
    ):
        return test_structures
    if n in (
        137,
        210,
        373,
        445,
        513,
        515,
        542,
    ):
        return test_paired
    if n in (
        203,
        218,
    ):
        return test_third
    if n in (
        303,
        313,
        335,
        363,
        372,
        397,
    ):
        return test_fourth
    if n in (
        384,
        427,
        519,
        535,
        558,
        559,
        589,
    ):
        return test_objects
    if n in (
        403,
        407,
        409,
        412,
        419,
        420,
        432,
        443,
        448,
        452,
        488,
        491,
        495,
        498,
    ):
        return test_fifth
    if n in (
        509,
        518,
        523,
        554,
        557,
        563,
        565,
        566,
        591,
        592,
    ):
        return test_sixth
    if n in (406, 435, 440, 460, 464):
        return test_fifth
    if n in (537, 501, 508):
        return test_sixth
    if n in (381, 449, 398):
        return test_objects
    if n in (476, 480):
        return test_fifth
    if n == 538:
        return test_paired
    if n <= 100:
        return test_core
    if n in (355, 337, 349, 368, 328, 330, 332, 324):
        return test_fourth
    if n in (219, 202, 273, 231, 223, 263):
        return test_third
    if n in (377, 220, 329, 113, 264):
        return test_paired
    if n in (133, 237, 282, 341, 374, 117):
        return test_structures
    if n in (110, 125, 143, 167):
        return test_paired
    return test_second


def check(t, n, fn, args, expected, public):
    if n in (427, 558):
        from unittest.mock import patch

        with patch.dict(fn.__globals__, {"Node": test_objects.Quad}):
            return module(n).check(t, n, fn, args, expected, public)
    if n == 384:
        from unittest.mock import patch

        obj = fn(*args[1][0])
        values = args[1][0][0]
        for call in args[0][1:]:
            out = getattr(obj, call)()
            if call == "reset":
                t.assertEqual(out, values)
            else:
                t.assertCountEqual(out, values)

                def reverse(a, size):
                    t.assertEqual(size, len(values))
                    t.assertEqual(list(a), values)
                    return list(reversed(a))

                with patch.dict(fn.shuffle.__globals__, {"sample": reverse}):
                    t.assertEqual(obj.shuffle(), values[::-1])
            out.append(None)
            t.assertEqual(obj.reset(), values)
        return
    module(n).check(t, n, fn, args, expected, public)


def generate(n):
    yield from module(n).generate(n)


class CandidateTests(unittest.TestCase):
    pass


required = set(
    [
        8,
        38,
        47,
        57,
        65,
        82,
        91,
        103,
        110,
        112,
        113,
        117,
        125,
        133,
        134,
        143,
        166,
        167,
        171,
        187,
        202,
        219,
        220,
        223,
        231,
        237,
        263,
        264,
        273,
        282,
        324,
        328,
        329,
        330,
        332,
        337,
        341,
        349,
        355,
        368,
        374,
        377,
        381,
        398,
        406,
        435,
        440,
        449,
        460,
        464,
        476,
        480,
        501,
        508,
        537,
        538,
        6,
        26,
        93,
        97,
        116,
        137,
        203,
        210,
        218,
        303,
        313,
        335,
        363,
        372,
        373,
        380,
        384,
        397,
        403,
        407,
        409,
        412,
        419,
        420,
        427,
        430,
        432,
        443,
        445,
        448,
        452,
        488,
        491,
        495,
        498,
        509,
        513,
        515,
        518,
        519,
        523,
        535,
        542,
        554,
        557,
        558,
        559,
        563,
        565,
        566,
        589,
        591,
        592,
    ]
)
for key in sorted(required, key=str):
    setattr(
        CandidateTests,
        "test_" + str(key).replace(" ", "_"),
        lambda self, n=key: BATCH.run(self, n, check, generate),
    )

if __name__ == "__main__":
    program = unittest.main(verbosity=2, exit=False)
    BATCH.finish(program.result, required)
