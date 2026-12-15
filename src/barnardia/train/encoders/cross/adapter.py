"""Train a low-rank update and fold it into an ordinary linear projection."""

import math
from copy import deepcopy

import torch
from torch import nn


class LowRankProjection(nn.Module):
    """Adapt a copy of a dense linear layer while keeping its original weights fixed."""

    def __init__(self, layer: nn.Linear, *, rank: int, alpha: float) -> None:
        super().__init__()
        if type(layer) is not nn.Linear or not layer.weight.is_floating_point():
            raise ValueError("expected a dense floating linear layer")
        if type(rank) is not int or not 1 <= rank <= min(layer.in_features, layer.out_features):
            raise ValueError("rank must fit both projection dimensions")
        if type(alpha) not in (float, int) or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")

        self.base = deepcopy(layer).requires_grad_(False)
        self.scale = alpha / rank
        options = {"device": layer.weight.device, "dtype": layer.weight.dtype}
        self.down = nn.Linear(layer.in_features, rank, bias=False, **options)
        self.up = nn.Linear(rank, layer.out_features, bias=False, **options)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the frozen projection plus the scaled low-rank update."""
        return self.base(inputs) + self.up(self.down(inputs)) * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """Return a separate frozen linear layer for inference, preserving any bias."""
        layer = deepcopy(self.base)
        layer.weight.add_(self.up.weight @ self.down.weight, alpha=self.scale)
        if not all(p.isfinite().all() for p in layer.parameters()):
            raise ValueError("nonfinite merged projection")

        return layer
