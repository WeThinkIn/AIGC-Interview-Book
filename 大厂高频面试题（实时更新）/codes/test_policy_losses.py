"""Run with: python -m unittest discover -s codes -p 'test_policy_losses.py'."""

import unittest

import torch
from policy_losses import dpo_loss, grpo_loss
from torch.testing import assert_close


class PolicyLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261130)

    def test_dpo_chain_rule_counts_beta_once(self):
        chosen = torch.tensor([-2.0, -8.0], dtype=torch.float64, requires_grad=True)
        rejected = torch.tensor([-4.0, -3.0], dtype=torch.float64, requires_grad=True)
        ref_c = torch.tensor([-3.0, -7.0], dtype=torch.float64, requires_grad=True)
        ref_r = torch.tensor([-4.0, -4.0], dtype=torch.float64, requires_grad=True)
        beta = 0.3
        loss = dpo_loss(chosen, rejected, ref_c, ref_r, beta)
        loss.backward()
        delta = (chosen - ref_c) - (rejected - ref_r)
        expected = -beta * torch.sigmoid(-beta * delta) / chosen.numel()
        assert_close(chosen.grad, expected)
        assert_close(rejected.grad, -expected)
        self.assertIsNone(ref_c.grad)
        self.assertIsNone(ref_r.grad)

    def test_dpo_extreme_margin_is_finite(self):
        x = torch.tensor([-10000.0, 0.0], requires_grad=True)
        zero = torch.zeros_like(x)
        loss = dpo_loss(x, zero, zero, zero, 1.0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_dpo_finite_difference(self):
        x = torch.randn(4, dtype=torch.float64, requires_grad=True)
        y = torch.randn(4, dtype=torch.float64, requires_grad=True)
        ref = torch.zeros_like(x)
        self.assertTrue(
            torch.autograd.gradcheck(lambda a, b: dpo_loss(a, b, ref, ref, 0.2), (x, y))
        )

    def test_equal_rewards_zero_policy_loss_and_gradient(self):
        current = torch.zeros((2, 4, 3), requires_grad=True)
        loss, advantage = grpo_loss(
            current,
            current.detach(),
            torch.ones((2, 4)),
            torch.ones_like(current, dtype=torch.bool),
        )
        loss.backward()
        assert_close(advantage, torch.zeros_like(advantage))
        self.assertEqual(loss.item(), 0)
        assert_close(current.grad, torch.zeros_like(current))

    def test_zero_scalar_nonzero_gradient_and_frozen_old_reward(self):
        current = torch.zeros((1, 2, 1), dtype=torch.float64, requires_grad=True)
        old = current.detach().clone().requires_grad_()
        reward = torch.tensor([[0.0, 1.0]], dtype=torch.float64, requires_grad=True)
        loss, advantage = grpo_loss(
            current, old, reward, torch.ones_like(current, dtype=torch.bool)
        )
        loss.backward()
        self.assertEqual(loss.item(), 0)
        assert_close(
            current.grad.flatten(),
            torch.tensor([0.5, -0.5], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-7,
        )
        self.assertIsNone(old.grad)
        self.assertIsNone(reward.grad)
        self.assertFalse(advantage.requires_grad)

    def test_additive_reward_shift(self):
        current = torch.zeros((1, 3, 2), dtype=torch.float64)
        mask = torch.ones_like(current, dtype=torch.bool)
        reward = torch.tensor([[0.0, 1.0, 3.0]], dtype=torch.float64)
        _, before = grpo_loss(current, current, reward, mask)
        _, after = grpo_loss(current, current, reward + 100, mask)
        assert_close(before, after)

    def test_population_std_not_standard_error(self):
        current = torch.zeros((1, 4, 1), dtype=torch.float64)
        reward = torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float64)
        _, advantage = grpo_loss(
            current, current, reward, torch.ones_like(current, dtype=torch.bool)
        )
        assert_close(
            advantage,
            torch.tensor([[-1.0, -1.0, 1.0, 1.0]], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-7,
        )

    def test_padding_nan_is_ignored_and_has_zero_gradient(self):
        current = torch.tensor(
            [[[0.0, float("nan")], [0.0, 0.0]]], dtype=torch.float64, requires_grad=True
        )
        old = torch.zeros_like(current)
        mask = torch.tensor([[[True, False], [True, True]]])
        loss, _ = grpo_loss(current, old, torch.tensor([[0.0, 1.0]]), mask)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(current.grad).all().item())
        self.assertEqual(current.grad[0, 0, 1].item(), 0)
        self.assertAlmostEqual(loss.item(), -1 / 3, places=6)

    def test_asymmetric_clipping_gradient_direction(self):
        current = torch.tensor(
            [[[torch.log(torch.tensor(0.7))], [torch.log(torch.tensor(1.25))]]],
            requires_grad=True,
        )
        mask = torch.ones_like(current, dtype=torch.bool)
        loss, _ = grpo_loss(
            current,
            torch.zeros_like(current),
            torch.tensor([[0.0, 1.0]]),
            mask,
            clip_low=0.2,
            clip_high=0.28,
        )
        loss.backward()
        self.assertEqual(current.grad[0, 0, 0].item(), 0)
        self.assertLess(current.grad[0, 1, 0].item(), 0)

    def test_grpo_finite_difference(self):
        current = (torch.randn((2, 3, 4), dtype=torch.float64) * 0.02).requires_grad_()
        old = torch.zeros_like(current)
        reward = torch.tensor([[0.0, 1.0, 0.3], [0.2, 0.8, 1.0]], dtype=torch.float64)
        mask = torch.ones_like(current, dtype=torch.bool)
        mask[0, 0, 2:] = False
        self.assertTrue(
            torch.autograd.gradcheck(lambda x: grpo_loss(x, old, reward, mask)[0], (current,))
        )

    def test_low_precision_accumulates_in_float32(self):
        for dtype in (torch.float16, torch.bfloat16):
            current = torch.zeros((1, 2, 2), dtype=dtype, requires_grad=True)
            loss, _ = grpo_loss(
                current,
                current.detach(),
                torch.tensor([[0.0, 1.0]]),
                torch.ones_like(current, dtype=torch.bool),
            )
            self.assertEqual(loss.dtype, torch.float32)
            loss.backward()
            self.assertTrue(torch.isfinite(current.grad).all().item())

    def test_empty_response_and_ratio_overflow_rejected(self):
        current = torch.zeros((1, 2, 1))
        reward = torch.tensor([[0.0, 1.0]])
        with self.assertRaises(ValueError):
            grpo_loss(current, current, reward, torch.zeros_like(current, dtype=torch.bool))
        with self.assertRaises(FloatingPointError):
            grpo_loss(
                current + 1000, current, reward, torch.ones_like(current, dtype=torch.bool)
            )

    def test_ddp_token_weighting_algebra(self):
        theta = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        counts = [2, 8]
        sums = [2 * theta**2, 8 * (theta - 1) ** 2]
        global_gradient = torch.autograd.grad(
            sum(sums) / sum(counts), theta, retain_graph=True
        )[0]
        local_gradients = [
            torch.autograd.grad(2 * numerator / sum(counts), theta, retain_graph=True)[0]
            for numerator in sums
        ]
        assert_close(sum(local_gradients) / 2, global_gradient)
        wrong = torch.autograd.grad(sum(s / n for s, n in zip(sums, counts)) / 2, theta)[0]
        self.assertNotAlmostEqual(wrong.item(), global_gradient.item())


if __name__ == "__main__":
    unittest.main()
