import math
import unittest

import torch
from torch import nn

from attention_math import (
    MultiHeadAttention,
    apply_rope,
    infonce,
    masked_mean_pool,
    masked_softmax,
    multi_positive_loss,
    unit_normalize,
)


class AttentionMathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261201)

    def test_softmax_extreme_and_fully_masked(self):
        scores = torch.tensor([[1000.0, 1001.0, float("nan")], [1.0, 2.0, 3.0]])
        allowed = torch.tensor([[True, True, False], [False, False, False]])
        actual = masked_softmax(scores, allowed)
        expected = torch.tensor([[1 / (1 + math.e), math.e / (1 + math.e), 0], [0, 0, 0]])
        torch.testing.assert_close(actual, expected)

    def test_masked_softmax_gradient(self):
        x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[True, False, True], [False, False, False]])
        self.assertTrue(torch.autograd.gradcheck(lambda t: masked_softmax(t, mask), (x,)))

    def test_mha_matches_independent_torch_module(self):
        custom = MultiHeadAttention(12, 3).double().eval()
        reference = nn.MultiheadAttention(12, 3, dropout=0, bias=False, batch_first=True).double()
        with torch.no_grad():
            reference.in_proj_weight.copy_(torch.cat([
                custom.q_proj.weight, custom.k_proj.weight, custom.v_proj.weight,
            ]))
            reference.out_proj.weight.copy_(custom.out_proj.weight)
        x = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
        memory = torch.randn(2, 7, 12, dtype=torch.float64, requires_grad=True)
        allowed = torch.ones(5, 7, dtype=torch.bool)
        allowed[:, -2:] = False
        actual = custom(x, memory, allowed=allowed)
        expected, _ = reference(x, memory, memory, attn_mask=~allowed, need_weights=True)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        grad_a = torch.autograd.grad(actual.square().sum(), (x, memory), retain_graph=True)
        grad_b = torch.autograd.grad(expected.square().sum(), (x, memory))
        for a, b in zip(grad_a, grad_b):
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)

    def test_causal_prefix_is_independent_of_future(self):
        model = MultiHeadAttention(8, 2).double().eval()
        x = torch.randn(1, 6, 8, dtype=torch.float64)
        changed = x.clone()
        changed[:, 3:] *= 100
        torch.testing.assert_close(model(x, causal=True)[:, :3], model(changed, causal=True)[:, :3])

    def test_rectangular_causal_offset_matches_full_attention(self):
        model = MultiHeadAttention(8, 2).double().eval()
        x = torch.randn(2, 7, 8, dtype=torch.float64)
        expected = model(x, causal=True)[:, 5:]
        actual = model(x[:, 5:], x, causal=True, query_start=5)
        torch.testing.assert_close(actual, expected)

    def test_fully_masked_mha_returns_zero(self):
        model = MultiHeadAttention(8, 2).eval()
        x = torch.randn(2, 3, 8)
        mask = torch.zeros(2, 1, 3, 3, dtype=torch.bool)
        torch.testing.assert_close(model(x, allowed=mask), torch.zeros_like(x))

    def test_rope_preserves_norm_and_relative_dot_product(self):
        q = torch.randn(1, 8, dtype=torch.float64)
        k = torch.randn(1, 8, dtype=torch.float64)
        at_m = apply_rope(q, torch.tensor([7]))
        at_n = apply_rope(k, torch.tensor([11]))
        relative = apply_rope(k, torch.tensor([4]))
        torch.testing.assert_close(at_m.norm(), q.norm())
        torch.testing.assert_close((at_m * at_n).sum(), (q * relative).sum())

    def test_rope_exact_first_pair_and_gradient(self):
        x = torch.tensor([[1.0, 0.0, 2.0, 0.0]], dtype=torch.float64, requires_grad=True)
        result = apply_rope(x, torch.tensor([1]))
        expected = torch.tensor([[math.cos(1), math.sin(1), 2 * math.cos(0.01), 2 * math.sin(0.01)]], dtype=torch.float64)
        torch.testing.assert_close(result, expected)
        self.assertTrue(torch.autograd.gradcheck(lambda t: apply_rope(t, torch.tensor([3])), (x,)))

    def test_pooling_excludes_nan_padding_and_uses_fp32(self):
        x = torch.tensor([[[60000.0, 60000.0]] * 4 + [[float("nan"), float("nan")]]], dtype=torch.float16)
        actual = masked_mean_pool(x, torch.tensor([[True, True, True, True, False]]))
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, torch.full((1, 2), 60000.0))

    def test_pooling_matches_variable_length_oracle_and_gradient(self):
        x = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[False, False, True, True, True], [True, True, False, False, False]])
        expected = torch.stack([x[0, 2:].mean(0), x[1, :2].mean(0)])
        torch.testing.assert_close(masked_mean_pool(x, mask), expected)
        self.assertTrue(torch.autograd.gradcheck(lambda t: masked_mean_pool(t, mask), (x,)))

    def test_empty_pool_and_nonfinite_valid_values_fail(self):
        with self.assertRaises(ValueError):
            masked_mean_pool(torch.zeros(1, 2, 3), torch.zeros(1, 2, dtype=torch.bool))
        with self.assertRaises(ValueError):
            masked_mean_pool(torch.full((1, 1, 2), float("nan")), torch.ones(1, 1, dtype=torch.bool))
        with self.assertRaises(ValueError):
            unit_normalize(torch.zeros(2, 3))

    def test_infonce_matches_scalar_oracle(self):
        q = torch.tensor([[1.0, 0], [0, 1]], dtype=torch.float64)
        expected = math.log1p(math.exp(-2))
        self.assertAlmostEqual(infonce(q, q, 0.5).item(), expected, places=12)
        self.assertAlmostEqual(infonce(q, q, 0.5, symmetric=True).item(), expected, places=12)

    def test_infonce_gradients(self):
        q = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        k = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: infonce(a, b, 0.7, symmetric=True), (q, k)))

    def test_multi_positive_objectives_differ(self):
        logits = torch.tensor([[2.0, -1.0, 0.0]], dtype=torch.float64)
        positive = torch.tensor([[True, True, False]])
        denom = math.exp(2) + math.exp(-1) + 1
        set_expected = -math.log((math.exp(2) + math.exp(-1)) / denom)
        mean_expected = -(math.log(math.exp(2) / denom) + math.log(math.exp(-1) / denom)) / 2
        self.assertAlmostEqual(multi_positive_loss(logits, positive, mode="set").item(), set_expected)
        self.assertAlmostEqual(multi_positive_loss(logits, positive).item(), mean_expected)
        self.assertGreater(mean_expected, set_expected)

    def test_contract_errors(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(7, 2)
        with self.assertRaises(ValueError):
            apply_rope(torch.ones(2, 3), torch.arange(2))
        with self.assertRaises(TypeError):
            masked_softmax(torch.ones(2, 3), torch.ones(2, 3))
        with self.assertRaises(ValueError):
            infonce(torch.ones(2, 3), torch.ones(2, 3), 0)
        with self.assertRaises(ValueError):
            multi_positive_loss(torch.ones(2, 3), torch.zeros(2, 3, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
