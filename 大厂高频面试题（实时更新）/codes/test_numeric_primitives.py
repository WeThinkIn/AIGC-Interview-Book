import unittest

import numpy as np
import torch

from numeric_primitives import (
    discrete_kl,
    gradient_descent,
    linear_mse_loss_grads,
    tanh_regression_loss_grads,
)


class NumericChecks(unittest.TestCase):
    def test_tanh_every_parameter_finite_difference(self):
        rng = np.random.default_rng(20261201)
        x, y = rng.normal(size=(4, 3)), rng.normal(size=(4, 1))
        parameters = [
            rng.normal(size=(3, 5)),
            rng.normal(size=(5,)),
            rng.normal(size=(5, 1)),
            rng.normal(size=(1,)),
        ]
        _, grads = tanh_regression_loss_grads(x, y, parameters)
        epsilon = 1e-6
        for parameter, grad in zip(parameters, grads):
            numeric = np.empty_like(parameter)
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + epsilon
                plus = tanh_regression_loss_grads(x, y, parameters)[0]
                parameter[index] = original - epsilon
                minus = tanh_regression_loss_grads(x, y, parameters)[0]
                parameter[index] = original
                numeric[index] = (plus - minus) / (2 * epsilon)
            np.testing.assert_allclose(grad, numeric, atol=2e-9, rtol=2e-7)

    def test_linear_gradient_and_convergence(self):
        rng = np.random.default_rng(92)
        x = rng.normal(size=(60, 3))
        y = x @ np.array([1.0, -2.0, 3.0]) + 0.7
        weights, bias = np.zeros(3), 0.0
        tx = torch.tensor(x, dtype=torch.float64)
        tw = torch.tensor(weights, dtype=torch.float64, requires_grad=True)
        tb = torch.tensor(bias, dtype=torch.float64, requires_grad=True)
        loss = ((tx @ tw + tb - torch.tensor(y)) ** 2).mean() / 2
        loss.backward()
        value, gw, gb = linear_mse_loss_grads(x, y, weights, bias)
        self.assertAlmostEqual(value, loss.item())
        np.testing.assert_allclose(gw, tw.grad.tolist())
        self.assertAlmostEqual(gb, tb.grad.item())
        for _ in range(500):
            _, gw, gb = linear_mse_loss_grads(x, y, weights, bias)
            weights -= 0.1 * gw
            bias -= 0.1 * gb
        np.testing.assert_allclose(weights, [1, -2, 3], atol=1e-10)
        self.assertAlmostEqual(bias, 0.7, places=10)

    def test_kl_support_and_direction(self):
        self.assertEqual(discrete_kl([0, 1], [0, 1]), 0.0)
        self.assertTrue(np.isinf(discrete_kl([0.5, 0.5], [1, 0])))
        p, q = np.array([0.1, 0.9]), np.array([0.6, 0.4])
        expected = torch.nn.functional.kl_div(
            torch.tensor(q).log(), torch.tensor(p), reduction="sum"
        ).item()
        self.assertAlmostEqual(discrete_kl(p, q), expected)
        self.assertNotAlmostEqual(discrete_kl(p, q), discrete_kl(q, p))
        for p, q in (([], []), ([1, -1], [0.5, 0.5]), ([0.1, 0.1], [0.5, 0.5])):
            with self.assertRaises(ValueError):
                discrete_kl(p, q)

    def test_descent_convergent_and_oscillating(self):
        f = lambda x: np.sum(x * x)
        grad = lambda x: 2 * x
        point, value, _, reason = gradient_descent(f, grad, [3.0, -4.0])
        self.assertEqual(reason, "gradient_tolerance")
        self.assertLess(value, 1e-16)
        _, value, iterations, reason = gradient_descent(f, grad, [1.0], step=1.0, limit=20)
        self.assertEqual((value, iterations, reason), (1.0, 20, "iteration_limit"))

    def test_contiguous_semantics_and_gradient(self):
        leaf = torch.arange(6.0, requires_grad=True)
        original = leaf.reshape(2, 3)
        transposed = original.t()
        self.assertFalse(transposed.is_contiguous())
        self.assertEqual(transposed.stride(), (1, 3))
        with self.assertRaises(RuntimeError):
            transposed.view(6)
        copied = transposed.contiguous()
        self.assertTrue(copied.is_contiguous())
        self.assertIs(copied.contiguous(), copied)
        self.assertNotEqual(copied.data_ptr(), original.data_ptr())
        torch.testing.assert_close(copied, transposed)
        copied.sum().backward()
        torch.testing.assert_close(leaf.grad, torch.ones(6))


if __name__ == "__main__":
    unittest.main()
