"""Readable CPU/GPU reference math for interview questions.

These implementations expose masks, precision, positions, and loss semantics.
They are correctness references, not replacements for fused production kernels.
Boolean masks use True for allowed/valid elements throughout this module.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _accumulation_type(tensor: Tensor) -> torch.dtype:
    if not tensor.is_floating_point():
        raise TypeError("expected a floating-point tensor")
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def masked_softmax(scores: Tensor, allowed: Tensor) -> Tensor:
    """Normalize the last axis; a fully masked row returns zeros."""
    dtype = _accumulation_type(scores)
    if scores.ndim == 0 or scores.shape[-1] == 0:
        raise ValueError("scores must have a nonempty last dimension")
    if allowed.dtype != torch.bool or allowed.device != scores.device:
        raise TypeError("allowed must be boolean and on the same device")
    mask = torch.broadcast_to(allowed, scores.shape)
    values = scores.to(dtype).masked_fill(~mask, 0)
    if not torch.isfinite(values).all():
        raise ValueError("unmasked scores must be finite")
    has_value = mask.any(dim=-1, keepdim=True)
    values = values.masked_fill(~mask, -torch.inf)
    # Do not evaluate softmax([-inf, ...]) for a fully masked row.
    values = torch.where(has_value, values, torch.zeros_like(values))
    return torch.softmax(values, dim=-1).masked_fill(~mask, 0)


class MultiHeadAttention(nn.Module):
    """Multi-head attention with explicit projections and causal offset.

    x: [batch, query_length, width]
    memory: [batch, key_length, width], defaults to x
    allowed: boolean, broadcastable to [batch, heads, query_length, key_length]
    query_start: absolute index of the first query, keys start at zero

    Bias-free projections make a fully masked query output exactly zero.
    Query padding is not inferred: use an appropriate allowed mask if needed.
    """

    def __init__(self, width: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if type(width) is not int or type(heads) is not int:
            raise TypeError("width and heads must be integers")
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("positive width must be divisible by positive heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        memory: Tensor | None = None,
        *,
        allowed: Tensor | None = None,
        causal: bool = False,
        query_start: int = 0,
    ) -> Tensor:
        memory = x if memory is None else memory
        if x.ndim != 3 or memory.ndim != 3:
            raise ValueError("x and memory must have three dimensions")
        batch, qlen, width = x.shape
        if width != self.width or memory.shape[0] != batch or memory.shape[2] != width:
            raise ValueError("batch and width must match the module and memory")
        if qlen == 0 or memory.shape[1] == 0:
            raise ValueError("query and key sequences must be nonempty")
        if type(query_start) is not int or query_start < 0:
            raise ValueError("query_start must be a nonnegative integer")
        klen = memory.shape[1]

        def split(projection: Tensor) -> Tensor:
            return projection.reshape(batch, -1, self.heads, self.head_width).transpose(1, 2)

        q = split(self.q_proj(x))
        k = split(self.k_proj(memory))
        v = split(self.v_proj(memory))
        dtype = _accumulation_type(q)
        scores = (q.to(dtype) @ k.to(dtype).transpose(-2, -1)) / math.sqrt(self.head_width)
        mask = torch.ones((qlen, klen), dtype=torch.bool, device=x.device)
        if causal:
            qpos = torch.arange(query_start, query_start + qlen, device=x.device)
            kpos = torch.arange(klen, device=x.device)
            mask = kpos[None, :] <= qpos[:, None]
        if allowed is not None:
            if allowed.dtype != torch.bool or allowed.device != x.device:
                raise TypeError("allowed must be boolean and on the input device")
            mask = mask & allowed
        weights = self.dropout(masked_softmax(scores, mask))
        attended = weights @ v.to(dtype)
        joined = attended.transpose(1, 2).reshape(batch, qlen, width).to(x.dtype)
        return self.out_proj(joined)


def apply_rope(x: Tensor, positions: Tensor, base: float = 10000.0) -> Tensor:
    """Rotate adjacent pairs in [..., sequence, width]; width must be even."""
    dtype = _accumulation_type(x)
    if x.ndim < 2 or x.shape[-1] == 0 or x.shape[-1] % 2:
        raise ValueError("x requires a positive even width and a sequence axis")
    if positions.ndim != 1 or positions.numel() != x.shape[-2]:
        raise ValueError("positions must have one value per sequence position")
    if not math.isfinite(base) or base <= 0:
        raise ValueError("base must be finite and positive")
    pos = positions.to(device=x.device, dtype=dtype)
    if not torch.isfinite(pos).all():
        raise ValueError("positions must be finite")
    width = x.shape[-1]
    exponent = torch.arange(0, width, 2, device=x.device, dtype=dtype) / width
    frequencies = base ** (-exponent)
    angles = pos[:, None] * frequencies[None, :]
    cosine, sine = angles.cos(), angles.sin()
    pairs = x.to(dtype).reshape(*x.shape[:-1], width // 2, 2)
    first, second = pairs.unbind(-1)
    rotated = torch.stack((first * cosine - second * sine, first * sine + second * cosine), -1)
    return rotated.flatten(-2).to(x.dtype)


def masked_mean_pool(hidden: Tensor, valid: Tensor) -> Tensor:
    """Return [batch, width] with FP32 or FP64 accumulation.

    Invalid padding values, including NaN, are excluded by selection.
    Empty valid sequences and nonfinite valid values are errors.
    """
    dtype = _accumulation_type(hidden)
    if hidden.ndim != 3 or valid.shape != hidden.shape[:2]:
        raise ValueError("hidden [B,T,D] and valid [B,T] must agree")
    if valid.dtype != torch.bool or valid.device != hidden.device:
        raise TypeError("valid must be boolean and on the same device")
    counts = valid.sum(dim=1, keepdim=True)
    if not (counts > 0).all():
        raise ValueError("each sequence requires at least one valid token")
    values = hidden.to(dtype).masked_fill(~valid[..., None], 0)
    if not torch.isfinite(values).all():
        raise ValueError("valid hidden states must be finite")
    return values.sum(dim=1) / counts.to(dtype)


def unit_normalize(x: Tensor) -> Tensor:
    """Normalize nonzero finite vectors using an accumulation dtype."""
    values = x.to(_accumulation_type(x))
    if not torch.isfinite(values).all():
        raise ValueError("vectors must be finite")
    norms = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
    if not ((norms > 0) & torch.isfinite(norms)).all():
        raise ValueError("vectors need finite positive norms")
    return values / norms


def infonce(query: Tensor, item: Tensor, temperature: float, *, symmetric: bool = False) -> Tensor:
    """Diagonal-positive cosine InfoNCE for a single, nonempty batch."""
    if query.ndim != 2 or query.shape != item.shape or query.shape[0] == 0:
        raise ValueError("query and item must have the same nonempty [B,D] shape")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    q, k = unit_normalize(query), unit_normalize(item)
    scores = q @ k.T / temperature
    labels = torch.arange(scores.shape[0], device=scores.device)
    loss = F.cross_entropy(scores, labels)
    return (loss + F.cross_entropy(scores.T, labels)) / 2 if symmetric else loss


def multi_positive_loss(scores: Tensor, positive: Tensor, *, mode: str = "mean_log") -> Tensor:
    """Contrast set probability or average log probability of positives.

    All columns are eligible candidates. Each row needs at least one positive.
    Scores already include the selected temperature and similarity function.
    """
    values = scores.to(_accumulation_type(scores))
    if scores.ndim != 2 or 0 in scores.shape or positive.shape != scores.shape:
        raise ValueError("scores and positive must have the same nonempty [B,K] shape")
    if positive.dtype != torch.bool or positive.device != scores.device:
        raise TypeError("positive must be boolean and on the same device")
    if not torch.isfinite(values).all() or not positive.any(dim=1).all():
        raise ValueError("scores must be finite and each row needs a positive")
    if mode == "set":
        numerator = torch.logsumexp(values.masked_fill(~positive, -torch.inf), dim=1)
        return (torch.logsumexp(values, dim=1) - numerator).mean()
    if mode == "mean_log":
        log_probs = F.log_softmax(values, dim=1).masked_fill(~positive, 0)
        return (-log_probs.sum(dim=1) / positive.sum(dim=1)).mean()
    raise ValueError("mode must be 'set' or 'mean_log'")
