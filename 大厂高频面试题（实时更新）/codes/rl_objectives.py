"""Teaching objectives, not a trainer: PPO, GAE, sequence surrogate, reward loss."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def _same_finite(*tensors: Tensor) -> None:
    first = tensors[0]
    if first.numel() == 0:
        raise ValueError("inputs must be nonempty")
    for tensor in tensors:
        if tensor.shape != first.shape or tensor.device != first.device:
            raise ValueError("shapes and devices must match")
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all().item():
            raise ValueError("inputs must be finite floating-point tensors")


def reward_pair_loss(chosen: Tensor, rejected: Tensor) -> Tensor:
    """Mean Bradley-Terry loss on scalar reward differences."""
    _same_finite(chosen, rejected)
    if chosen.ndim != 1:
        raise ValueError("rewards must have shape [B]")
    return F.softplus(-(chosen - rejected)).mean()


def ppo_policy_loss(
    current: Tensor, old: Tensor, advantage: Tensor, mask: Tensor, clip: float = 0.2
) -> Tensor:
    """Global valid-action mean; old probabilities and advantages are detached.

    Inputs have equal shape. No critic, entropy, KL or value clipping is added.
    Padding log probabilities must also be finite in this reference function.
    """
    _same_finite(current, old, advantage)
    if (
        mask.shape != current.shape
        or mask.dtype != torch.bool
        or mask.device != current.device
    ):
        raise ValueError("mask must match shape/device and have boolean dtype")
    if not mask.any().item() or not math.isfinite(clip) or not 0 <= clip < 1:
        raise ValueError("need valid actions and 0 <= clip < 1")
    dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
    delta = torch.where(mask, current.to(dtype) - old.detach().to(dtype), 0.0)
    ratio = delta.exp()
    if not torch.isfinite(ratio).all().item():
        raise FloatingPointError("importance-ratio overflow")
    fixed_advantage = advantage.detach().to(dtype)
    surrogate = torch.minimum(
        ratio * fixed_advantage, ratio.clamp(1 - clip, 1 + clip) * fixed_advantage
    )
    return -surrogate[mask].mean()


@torch.no_grad()
def generalized_advantage(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    bootstrap: Tensor,
    continuation: Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[Tensor, Tensor]:
    """GAE over [T, B] transitions, with separate bootstrap and trace masks.

    True terminal: bootstrap=False, continuation=False.
    Time-limit truncation: bootstrap=True, continuation=False, next_values must
    evaluate the final observation, not the automatically reset observation.
    Every supplied transition is valid; split or trim padding before calling.
    """
    _same_finite(rewards, values, next_values)
    if rewards.ndim != 2:
        raise ValueError("expected [T, B]")
    for mask in (bootstrap, continuation):
        if (
            mask.shape != rewards.shape
            or mask.device != rewards.device
            or mask.dtype != torch.bool
        ):
            raise ValueError("masks must be boolean [T, B] on the same device")
    if (continuation & ~bootstrap).any().item():
        raise ValueError("a terminal transition cannot continue the trace")
    if not (
        math.isfinite(gamma)
        and math.isfinite(lam)
        and 0 <= gamma <= 1
        and 0 <= lam <= 1
    ):
        raise ValueError("gamma and lambda must be in [0, 1]")
    dtype = torch.float64 if rewards.dtype == torch.float64 else torch.float32
    delta = (
        rewards.to(dtype) + gamma * bootstrap * next_values.to(dtype) - values.to(dtype)
    )
    advantages = torch.empty_like(delta)
    running = torch.zeros_like(delta[0])
    for index in range(delta.shape[0] - 1, -1, -1):
        running = delta[index] + gamma * lam * continuation[index] * running
        advantages[index] = running
    return advantages, advantages + values.to(dtype)


def dspo_sequence_loss(
    current: Tensor,
    old: Tensor,
    reward: Tensor,
    action_mask: Tensor,
    clip: float = 0.2,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Sequence surrogate with mixed binary-reward group filtering [B, G, T].

    Uses population standard deviation within each group. Returns loss and
    retained-group mask. Does not implement rollout resampling or paper systems.
    """
    _same_finite(current, old)
    if current.ndim != 3 or current.shape[1] < 2:
        raise ValueError("need [B, G, T] with G >= 2")
    if (
        action_mask.shape != current.shape
        or action_mask.dtype != torch.bool
        or action_mask.device != current.device
    ):
        raise ValueError("action mask must match log probabilities")
    if reward.shape != current.shape[:2] or reward.device != current.device:
        raise ValueError("rewards must have shape [B, G] on same device")
    if not (((reward == 0) | (reward == 1)).all().item()):
        raise ValueError("this filtering rule requires binary rewards")
    lengths = action_mask.sum(dim=-1)
    if not (lengths > 0).all().item():
        raise ValueError("each response must have an action token")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("epsilon must be positive and finite")
    dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
    fixed_reward = reward.detach().to(dtype)
    retained = (fixed_reward.sum(dim=1) > 0) & (
        fixed_reward.sum(dim=1) < reward.shape[1]
    )
    if not retained.any().item():
        raise ValueError("no mixed groups; bounded resampling belongs to caller")
    centered = fixed_reward - fixed_reward.mean(dim=1, keepdim=True)
    advantage = centered / (centered.square().mean(dim=1, keepdim=True).sqrt() + eps)
    mean_current = (
        torch.where(action_mask, current.to(dtype), 0.0).sum(dim=-1) / lengths
    )
    mean_old = (
        torch.where(action_mask, old.detach().to(dtype), 0.0).sum(dim=-1) / lengths
    )
    selected = retained[:, None].expand_as(advantage)
    loss = ppo_policy_loss(mean_current, mean_old, advantage, selected, clip)
    return loss, retained
