"""Single-device, dropless teaching MoE; not a production performance kernel."""

import torch
from torch import Tensor, nn


class SparseMoE(nn.Module):
    """Route finite non-padding tokens; return output and unscaled auxiliary loss."""

    def __init__(
        self,
        dimension: int,
        hidden: int,
        expert_count: int,
        top_k: int,
        *,
        normalize_selected: bool = False,
    ) -> None:
        super().__init__()
        if any(type(v) is not int or v <= 0 for v in (dimension, hidden, expert_count, top_k)):
            raise ValueError("all dimensions and top_k must be positive integers")
        if top_k > expert_count:
            raise ValueError("top_k cannot exceed expert_count")
        self.dimension = dimension
        self.top_k = top_k
        self.normalize_selected = normalize_selected
        self.router = nn.Linear(dimension, expert_count, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(dimension, hidden), nn.SiLU(), nn.Linear(hidden, dimension))
            for _ in range(expert_count)
        )

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        if inputs.ndim < 2 or inputs.shape[-1] != self.dimension or inputs.numel() == 0:
            raise ValueError("expected a nonempty (..., dimension) tensor")
        flat = inputs.reshape(-1, self.dimension)
        logits = self.router(flat)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        probabilities = logits.softmax(dim=-1)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        if self.normalize_selected:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(flat)
        for expert_index, expert in enumerate(self.experts):
            token_index, slot = torch.where(indices == expert_index)
            if token_index.numel() == 0:
                continue
            contribution = expert(flat[token_index])
            gate = weights[token_index, slot].to(contribution.dtype).unsqueeze(-1)
            output.index_add_(0, token_index, contribution * gate)
        counts = torch.bincount(indices.reshape(-1), minlength=len(self.experts))
        fractions = counts.to(probabilities.dtype) / indices.numel()
        auxiliary = len(self.experts) * (fractions * probabilities.mean(dim=0)).sum()
        return output.reshape_as(inputs), auxiliary
