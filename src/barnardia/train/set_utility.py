"""Learn additive and joint reader value from small panels of evidence."""

from __future__ import annotations

import torch
from torch import nn


class EvidenceSetValue(nn.Module):
    """Predict utility relative to the empty context with shared document features.

    Train the individual contributions against marginal gains. Regress the
    joint scores on observed subset rewards minus the empty reward. At
    inference, provide only the membership rows for eligible actions.
    """

    def __init__(self, width: int, hidden: int = 16) -> None:
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, hidden)):
            raise ValueError("expected positive feature and hidden widths")

        self.encode = nn.Sequential(nn.Linear(width, hidden), nn.GELU())
        self.contribution = nn.Linear(hidden, 1)
        self.interaction = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1, bias=False)
        )

    def forward(self, documents: torch.Tensor, membership: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score subsets in the supplied order, without using document positions.

        Args:
            documents: Finite [batch, documents, features] floating point inputs.
            membership: Boolean [sets, documents] mask shared across the batch.

        Returns:
            Joint values [batch, sets] and individual gains [batch, documents].

        Raises:
            ValueError: For incompatible panels or nonfinite values.
        """
        if (
            documents.ndim != 3
            or not documents.numel()
            or documents.size(-1) != self.encode[0].in_features
            or not documents.is_floating_point()
            or not documents.isfinite().all()
        ):
            raise ValueError("expected finite document features")
        if (
            membership.ndim != 2
            or membership.dtype != torch.bool
            or not membership.size(0)
            or membership.size(1) != documents.size(1)
        ):
            raise ValueError("expected one boolean membership column per document")

        states = self.encode(documents)
        gains = self.contribution(states).squeeze(-1)
        mask = membership.to(states)
        pooled = mask @ states

        # Subtract the learned offset so the empty set always has zero value.
        joint = self.interaction(pooled) - self.interaction(torch.zeros_like(pooled[:, :1]))
        values = gains @ mask.T + joint.squeeze(-1)
        if not values.isfinite().all() or not gains.isfinite().all():
            raise ValueError("nonfinite evidence utility")
        return values, gains
