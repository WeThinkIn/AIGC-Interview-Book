import math
import unittest

import torch

from rl_objectives import (
    dspo_sequence_loss,
    generalized_advantage,
    ppo_policy_loss,
    reward_pair_loss,
)


class ObjectiveTests(unittest.TestCase):
    def test_ppo_sign_dependent_clip_gradient(self):
        current = torch.tensor(
            [math.log(1.5)] * 2 + [math.log(0.5)] * 2,
            dtype=torch.float64,
            requires_grad=True,
        )
        old = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        advantage = torch.tensor(
            [1.0, -1.0, 1.0, -1.0], dtype=torch.float64, requires_grad=True
        )
        loss = ppo_policy_loss(current, old, advantage, torch.ones(4, dtype=torch.bool))
        loss.backward()
        torch.testing.assert_close(
            current.grad, torch.tensor([0.0, 0.375, -0.125, 0.0], dtype=torch.float64)
        )
        self.assertIsNone(old.grad)
        self.assertIsNone(advantage.grad)

    def test_gae_against_explicit_lambda_sum_and_truncation(self):
        rewards = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float64)
        values = torch.tensor([[0.5], [0.8], [1.2], [1.5]], dtype=torch.float64)
        next_values = torch.tensor([[0.8], [8.0], [1.5], [9.0]], dtype=torch.float64)
        bootstrap = torch.tensor([[True], [True], [True], [False]])
        continuation = torch.tensor([[True], [False], [True], [False]])
        gamma, lam = 0.9, 0.8
        advantages, returns = generalized_advantage(
            rewards, values, next_values, bootstrap, continuation, gamma, lam
        )
        deltas = [1 + 0.9 * 0.8 - 0.5, 2 + 0.9 * 8 - 0.8, 3 + 0.9 * 1.5 - 1.2, 4 - 1.5]
        expected = []
        for start in range(4):
            total = 0.0
            for end in range(start, 4):
                total += (gamma * lam) ** (end - start) * deltas[end]
                if not continuation[end, 0]:
                    break
            expected.append([total])
        torch.testing.assert_close(
            advantages, torch.tensor(expected, dtype=torch.float64)
        )
        torch.testing.assert_close(returns, advantages + values)

    def test_reward_offset_invariance_and_extreme_stability(self):
        first = torch.tensor(
            [1000.0, -1000.0, 0.0], dtype=torch.float64, requires_grad=True
        )
        second = torch.zeros_like(first)
        loss = reward_pair_loss(first, second)
        shifted = reward_pair_loss(first + 35, second + 35)
        torch.testing.assert_close(loss, shifted)
        loss.backward()
        self.assertTrue(torch.isfinite(first.grad).all())
        self.assertLess(first.grad[1].item(), 0)

    def test_dspo_filter_mask_and_geometric_mean(self):
        current = torch.tensor(
            [[[0.1, 0.3, 9.0], [-0.2, 8.0, 8.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        old = torch.zeros_like(current, requires_grad=True)
        mask = torch.tensor(
            [[[1, 1, 0], [1, 0, 0]], [[1, 1, 1], [1, 1, 1]]], dtype=torch.bool
        )
        reward = torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
        loss, retained = dspo_sequence_loss(current, old, reward, mask, clip=0.5)
        factor = 0.5 / (0.5 + 1e-8)
        expected = -(math.exp(0.2) - math.exp(-0.2)) * factor / 2
        self.assertAlmostEqual(loss.item(), expected, places=12)
        self.assertEqual(retained.tolist(), [True, False])
        loss.backward()
        self.assertTrue((current.grad[~mask] == 0).all())
        self.assertTrue((current.grad[1] == 0).all())
        self.assertIsNone(old.grad)
        with self.assertRaises(ValueError):
            dspo_sequence_loss(current, old, torch.ones_like(reward), mask)


if __name__ == "__main__":
    unittest.main()
