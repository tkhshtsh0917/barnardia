"""Estimate passage sufficiency separately for each question."""

from __future__ import annotations

import torch
from torch import nn


class IntentSupport(nn.Module):
    """Predict support logits without forcing any passage to be selected.

    Use the same feature definition for all question-passage pairs. Each
    score uses the pair and the mean representation of the other available
    passages for that question. Train against binary support labels, with
    all-negative rows for missing evidence and multiple positives when valid.
    """

    def __init__(self, width: int, hidden: int = 16) -> None:
        super().__init__()
        if any(type(n) is not int or n <= 0 for n in (width, hidden)):
            raise ValueError("expected positive feature and hidden widths")

        self.encode = nn.Sequential(nn.Linear(width, hidden), nn.GELU())
        self.score = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return logits for [batch, questions, passages, features] input.

        Pass only available passages or use a separate panel for each
        distinct set of available sources. Padding affects the context.
        """
        if (
            features.ndim != 4
            or not features.numel()
            or features.size(-1) != self.encode[0].in_features
            or not features.is_floating_point()
            or not features.isfinite().all()
        ):
            raise ValueError("expected finite question-passage features with the configured width")

        states = self.encode(features)
        others = states.sum(dim=2, keepdim=True) - states
        context = others / max(1, features.size(2) - 1)
        logits = self.score(torch.cat((states, context), dim=-1)).squeeze(-1)
        if not logits.isfinite().all():
            raise ValueError("nonfinite support logits")
        return logits
