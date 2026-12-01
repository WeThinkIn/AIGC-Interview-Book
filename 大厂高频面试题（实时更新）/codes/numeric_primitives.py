"""Small NumPy reference functions for gradient and probability checks."""

from __future__ import annotations

import numpy as np


def tanh_regression_loss_grads(x, y, parameters):
    """Finite float arrays: X=(n,d), y=(n,1); loss=||prediction-y||^2/(2n)."""
    w1, b1, w2, b2 = parameters
    hidden = np.tanh(x @ w1 + b1)
    prediction = hidden @ w2 + b2
    error = prediction - y
    loss = np.sum(error * error) / (2 * len(x))
    output_grad = error / len(x)
    hidden_grad = (output_grad @ w2.T) * (1 - hidden * hidden)
    grads = (
        x.T @ hidden_grad,
        hidden_grad.sum(axis=0),
        hidden.T @ output_grad,
        output_grad.sum(axis=0),
    )
    return float(loss), grads


def linear_mse_loss_grads(x, y, weights, bias):
    """Finite float arrays: X=(n,d), y=(n,); loss=||Xw+b-y||^2/(2n)."""
    error = x @ weights + bias - y
    loss = np.dot(error, error) / (2 * len(x))
    return float(loss), x.T @ error / len(x), float(error.mean())


def discrete_kl(p, q):
    """KL(p||q) in nats, including zero-support infinity; no silent smoothing."""
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if p.ndim != 1 or p.shape != q.shape or p.size == 0:
        raise ValueError("nonempty same-shape probability vectors required")
    for value in (p, q):
        if not np.all(np.isfinite(value)) or np.any(value < 0):
            raise ValueError("probabilities must be finite and nonnegative")
        if not np.isclose(value.sum(), 1.0, rtol=1e-10, atol=1e-12):
            raise ValueError("probabilities must sum to one")
    active = p > 0
    if np.any(q[active] == 0):
        return float("inf")
    return float(np.sum(p[active] * (np.log(p[active]) - np.log(q[active]))))


def gradient_descent(function, gradient, initial, *, step=0.1, tolerance=1e-8, limit=1000):
    """Fixed-step unconstrained descent; does not certify a global optimum."""
    if not np.isfinite(step) or step <= 0 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("step and tolerance must be finite and positive")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    point = np.array(initial, dtype=np.float64, copy=True)
    for iteration in range(limit + 1):
        value = float(function(point))
        grad = np.asarray(gradient(point), dtype=np.float64)
        if grad.shape != point.shape:
            raise ValueError("gradient shape differs from point")
        if not np.isfinite(value) or not np.all(np.isfinite(grad)):
            raise FloatingPointError("nonfinite objective or gradient")
        if np.linalg.norm(grad.reshape(-1)) <= tolerance:
            return point, value, iteration, "gradient_tolerance"
        if iteration < limit:
            point -= step * grad
    return point, value, limit, "iteration_limit"
