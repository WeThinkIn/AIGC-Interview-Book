"""Dense real-valued AdamW reference; no fused or distributed execution."""

from __future__ import annotations

import math

import torch
from torch import Tensor


class AdamWReference:
    """Store parameter-local moments and steps, following basic AdamW semantics."""

    def __init__(
        self, parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ):
        self.parameters = list(parameters)
        if len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError("duplicate parameters")
        beta1, beta2 = betas
        if not all(math.isfinite(x) for x in (lr, beta1, beta2, eps, weight_decay)):
            raise ValueError("hyperparameters must be finite")
        if (
            lr < 0
            or eps <= 0
            or weight_decay < 0
            or not (0 <= beta1 < 1 and 0 <= beta2 < 1)
        ):
            raise ValueError("invalid hyperparameters")
        if any(not p.is_floating_point() or p.is_complex() for p in self.parameters):
            raise TypeError("parameters must be real floating-point tensors")
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.state: dict[Tensor, tuple[int, Tensor, Tensor]] = {}

    @torch.no_grad()
    def step(self) -> None:
        beta1, beta2 = self.betas
        for parameter in self.parameters:
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.is_sparse:
                raise ValueError("sparse gradients are unsupported")
            if parameter not in self.state:
                self.state[parameter] = (
                    0,
                    torch.zeros_like(parameter),
                    torch.zeros_like(parameter),
                )
            step, first, second = self.state[parameter]
            step += 1
            parameter.mul_(1 - self.lr * self.weight_decay)
            first.mul_(beta1).add_(gradient, alpha=1 - beta1)
            second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
            denominator = (second / (1 - beta2**step)).sqrt().add_(self.eps)
            parameter.addcdiv_(first, denominator, value=-self.lr / (1 - beta1**step))
            self.state[parameter] = step, first, second
