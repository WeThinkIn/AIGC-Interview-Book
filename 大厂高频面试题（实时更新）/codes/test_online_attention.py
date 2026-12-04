"""Independent dense/scalar oracles for online attention's invariants."""

import math
import unittest

import numpy as np
import torch
from numpy.testing import assert_allclose
from torch.nn import functional as F

from online_attention import online_attention


def scalar_oracle(q, k, v, mask):
    result = np.zeros((len(q), v.shape[1]), dtype=np.float64)
    for row in range(len(q)):
        indices = [col for col in range(len(k)) if mask[row, col]]
        if not indices:
            continue
        logits = [
            math.fsum(float(a) * float(b) for a, b in zip(q[row], k[col]))
            / math.sqrt(q.shape[1])
            for col in indices
        ]
        weights = [math.exp(score - max(logits)) for score in logits]
        total = math.fsum(weights)
        for dim in range(v.shape[1]):
            result[row, dim] = math.fsum(
                weight * float(v[col, dim]) / total
                for col, weight in zip(indices, weights)
            )
    return result


class OnlineAttentionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261201)

    def test_independent_torch_attention_across_tiles(self):
        for nq, nk, dim, value_dim in [(1, 1, 1, 2), (5, 13, 7, 3), (17, 9, 4, 8)]:
            q = self.rng.normal(size=(nq, dim))
            k = self.rng.normal(size=(nk, dim))
            v = self.rng.normal(size=(nk, value_dim))
            mask = self.rng.random((nq, nk)) > 0.4
            mask[:, 0] = True  # Older SDPA versions differ for all-masked rows.
            # Python lists avoid the optional NumPy C-ABI bridge on older Torch.
            expected = np.asarray(F.scaled_dot_product_attention(
                torch.tensor(q.tolist(), dtype=torch.float64),
                torch.tensor(k.tolist(), dtype=torch.float64),
                torch.tensor(v.tolist(), dtype=torch.float64),
                attn_mask=torch.tensor(mask.tolist(), dtype=torch.bool),
            ).tolist())
            for qb in (1, 4, 32):
                for kb in (1, 3, 8, 64):
                    with self.subTest(shape=(nq, nk, dim), qb=qb, kb=kb):
                        actual = online_attention(q, k, v, allowed=mask,
                                                  query_block=qb, key_block=kb)
                        assert_allclose(actual, expected, atol=2e-14, rtol=2e-13)

    def test_rescales_both_accumulators_when_later_maximum_increases(self):
        q = np.array([[1.0], [-1.0], [0.0]])
        k = np.array([[-1000.0], [-999.0], [998.0], [1000.0]])
        v = np.array([[7.0, -3.0], [2.0, 6.0], [11.0, 4.0], [-1.0, 10.0]])
        mask = np.ones((3, 4), dtype=bool)
        expected = scalar_oracle(q, k, v, mask)
        for kb in (1, 2, 3):
            assert_allclose(online_attention(q, k, v, key_block=kb), expected,
                            atol=2e-14, rtol=2e-13)

    def test_masked_prefix_and_entire_row_are_finite(self):
        q = self.rng.normal(size=(3, 4))
        k = self.rng.normal(size=(9, 4))
        v = self.rng.normal(size=(9, 5))
        mask = np.zeros((3, 9), dtype=bool)
        mask[0, 6:] = True
        mask[2, [1, 8]] = True
        actual = online_attention(q, k, v, allowed=mask, query_block=2, key_block=3)
        assert_allclose(actual, scalar_oracle(q, k, v, mask), atol=2e-14, rtol=2e-13)
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(np.array_equal(actual[1], np.zeros(5)))

    def test_causal_suffix_matches_full_sequence(self):
        q = self.rng.normal(size=(11, 6))
        k = self.rng.normal(size=(11, 6))
        v = self.rng.normal(size=(11, 4))
        causal = np.arange(11)[None, :] <= np.arange(11)[:, None]
        full = scalar_oracle(q, k, v, causal)
        result = online_attention(q[-3:], k, v, allowed=causal[-3:], key_block=4)
        assert_allclose(result, full[-3:], atol=2e-14, rtol=2e-13)

    def test_noncontiguous_inputs_are_not_mutated(self):
        q = self.rng.normal(size=(7, 10))[:, ::2]
        k = self.rng.normal(size=(13, 10))[:, ::2]
        v = self.rng.normal(size=(13, 6))[::-1, ::2]
        snapshots = [array.copy() for array in (q, k, v)]
        mask = self.rng.random((7, 13)) > 0.2
        assert_allclose(online_attention(q, k, v, allowed=mask, key_block=4),
                        scalar_oracle(q, k, v, mask), atol=2e-14, rtol=2e-13)
        for original, snapshot in zip((q, k, v), snapshots):
            self.assertTrue(np.array_equal(original, snapshot))

    def test_empty_queries_or_keys(self):
        self.assertEqual(online_attention(np.zeros((0, 3)), np.zeros((4, 3)),
                                          np.zeros((4, 2))).shape, (0, 2))
        result = online_attention(np.zeros((5, 3)), np.zeros((0, 3)),
                                  np.zeros((0, 2)))
        self.assertTrue(np.array_equal(result, np.zeros((5, 2))))

    def test_invalid_contract(self):
        q, k, v = np.ones((2, 3)), np.ones((4, 3)), np.ones((4, 2))
        for kwargs in ({"key_block": 0}, {"query_block": True},
                       {"key_block": 1.5}, {"allowed": np.ones((2, 4))},
                       {"allowed": np.ones((2, 3), dtype=bool)}):
            with self.subTest(kwargs=str(kwargs)), self.assertRaises(ValueError):
                online_attention(q, k, v, **kwargs)
        for bad_q, bad_k, bad_v in (
            (q * np.nan, k, v), (q, k, v * np.inf),
            (q.astype(complex), k, v), (q, k[:, :2], v), (q, k, v[:2]),
            (q[:, :0], k[:, :0], v), (q, k, v[:, :0]),
        ):
            with self.assertRaises(ValueError):
                online_attention(bad_q, bad_k, bad_v)


if __name__ == "__main__":
    unittest.main()
