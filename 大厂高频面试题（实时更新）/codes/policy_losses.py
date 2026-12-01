"""Educational DPO and group-relative clipped losses.

Tensor operations are vectorized. These functions do not implement a distributed
trainer, sampling engine, KL regularizer, or a complete alignment recipe.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def _working_dtype(tensor: Tensor) -> torch.dtype:
    if not tensor.is_floating_point():
        raise TypeError("log probabilities must be floating point")
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def dpo_loss(
    chosen_logprob: Tensor,
    rejected_logprob: Tensor,
    reference_chosen: Tensor,
    reference_rejected: Tensor,
    beta: float = 0.1,
) -> Tensor:
    """Mean standard DPO loss; inputs are completion log-probability sums [B].

    The caller owns token shifting, completion masks, EOS, and truncation.
    Reference log probabilities are always detached.
    """
    tensors = (chosen_logprob, rejected_logprob, reference_chosen, reference_rejected)
    if chosen_logprob.ndim != 1 or chosen_logprob.numel() == 0:
        raise ValueError("completion log probabilities must be nonempty [B]")
    if any(t.shape != chosen_logprob.shape for t in tensors):
        raise ValueError("all log probabilities must have the same [B] shape")
    if any(t.device != chosen_logprob.device for t in tensors):
        raise ValueError("all tensors must share a device")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    dtype = _working_dtype(chosen_logprob)
    for tensor in tensors:
        _working_dtype(tensor)
        if not torch.isfinite(tensor).all().item():
            raise ValueError("log probabilities must be finite")
    chosen = chosen_logprob.to(dtype) - reference_chosen.detach().to(dtype)
    rejected = rejected_logprob.to(dtype) - reference_rejected.detach().to(dtype)
    return -F.logsigmoid(beta * (chosen - rejected)).mean()


def grpo_loss(
    logprob: Tensor,
    old_logprob: Tensor,
    reward: Tensor,
    mask: Tensor,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Clipped group-relative policy loss with global valid-token averaging.

    Log probabilities and boolean action mask: [B, G, T]; reward: [B, G].
    Uses population standard deviation within each prompt group. Every response
    must contain at least one action token. KL is deliberately not included.
    """
    if logprob.ndim != 3 or old_logprob.shape != logprob.shape:
        raise ValueError("log probabilities must have equal [B, G, T] shapes")
    batch, group, length = logprob.shape
    if batch < 1 or group < 2 or length < 1 or reward.shape != (batch, group):
        raise ValueError("need B >= 1, G >= 2, T >= 1 and reward [B, G]")
    if mask.shape != logprob.shape or mask.dtype != torch.bool:
        raise ValueError("mask must be boolean with shape [B, G, T]")
    if any(t.device != logprob.device for t in (old_logprob, reward, mask)):
        raise ValueError("all tensors must share a device")
    if not all(math.isfinite(v) for v in (clip_low, clip_high, eps)):
        raise ValueError("clipping bounds and epsilon must be finite")
    if not (0 <= clip_low < 1 and clip_high >= 0 and eps > 0):
        raise ValueError("invalid clipping bounds or normalization epsilon")
    if not (mask.sum(dim=-1) > 0).all().item():
        raise ValueError("every response must contain an action token")
    dtype = _working_dtype(logprob)
    _working_dtype(old_logprob)
    current = torch.where(mask, logprob.to(dtype), 0.0)
    old = torch.where(mask, old_logprob.detach().to(dtype), 0.0)
    rewards = reward.detach().to(dtype)
    if not all(torch.isfinite(t).all().item() for t in (current, old, rewards)):
        raise ValueError("valid log probabilities and rewards must be finite")
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    std = centered.square().mean(dim=1, keepdim=True).sqrt()
    advantage = (centered / (std + eps)).detach()
    ratio = (current - old).exp()
    if not torch.isfinite(ratio).all().item():
        raise FloatingPointError("importance ratio overflow; inspect policy mismatch")
    unbounded = ratio * advantage.unsqueeze(-1)
    bounded = ratio.clamp(1 - clip_low, 1 + clip_high) * advantage.unsqueeze(-1)
    token_loss = -torch.minimum(unbounded, bounded)
    loss = (token_loss * mask).sum() / mask.sum()
    return loss, advantage
