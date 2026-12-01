"""Fixed-posterior-variance DDPM equations; schedule index 0 is paper time t=1."""

from __future__ import annotations

import torch


class DDPMSchedule:
    def __init__(self, beta):
        if beta.ndim != 1 or beta.numel() == 0 or not beta.is_floating_point():
            raise ValueError("beta must be a nonempty floating-point vector")
        if not torch.isfinite(beta).all() or not ((beta > 0) & (beta < 1)).all():
            raise ValueError("all beta values must be finite and strictly in (0,1)")
        self.beta = beta.detach().clone()
        self.alpha = 1 - self.beta
        self.alpha_bar = self.alpha.cumprod(dim=0)
        previous = torch.cat((torch.ones_like(self.alpha_bar[:1]), self.alpha_bar[:-1]))
        self.posterior_variance = self.beta * (1 - previous) / (1 - self.alpha_bar)

    def _coefficient(self, values, steps, sample):
        if (
            sample.ndim < 1
            or steps.shape != (sample.shape[0],)
            or steps.dtype != torch.long
        ):
            raise ValueError("steps must be long [batch]")
        if sample.device != values.device or steps.device != values.device:
            raise ValueError("schedule, steps and sample must share a device")
        if ((steps < 0) | (steps >= self.beta.numel())).any():
            raise ValueError("step index outside schedule")
        return values[steps].reshape((-1,) + (1,) * (sample.ndim - 1))

    def add_noise(self, clean, steps, noise):
        if noise.shape != clean.shape or noise.device != clean.device:
            raise ValueError("clean and noise shapes/devices must match")
        alpha_bar = self._coefficient(self.alpha_bar, steps, clean)
        return alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * noise

    def reverse_step(self, noisy, steps, predicted_noise, noise):
        if any(
            t.shape != noisy.shape or t.device != noisy.device
            for t in (predicted_noise, noise)
        ):
            raise ValueError("all samples must have matching shapes/devices")
        beta = self._coefficient(self.beta, steps, noisy)
        alpha = self._coefficient(self.alpha, steps, noisy)
        alpha_bar = self._coefficient(self.alpha_bar, steps, noisy)
        variance = self._coefficient(self.posterior_variance, steps, noisy)
        mean = (noisy - beta / (1 - alpha_bar).sqrt() * predicted_noise) / alpha.sqrt()
        return mean + variance.sqrt() * noise
