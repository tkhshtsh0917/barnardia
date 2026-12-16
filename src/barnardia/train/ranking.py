"""Pairwise supervision weighted by changes in a ranking metric."""

import torch
from torch.nn import functional as F


def swap_loss(
    scores: torch.Tensor, gains: torch.Tensor, cutoff: int, *, membership_only: bool = False
) -> torch.Tensor:
    """Return a per-query loss for nonnegative linear gains and a fixed-width panel.

    Freeze the current ranks when computing the change in discounted gain.
    With membership_only, only pairs across the cutoff contribute.
    """
    if scores.ndim != 2 or scores.shape != gains.shape or not scores.shape[1]:
        raise ValueError("scores and gains must be matching nonempty-width matrices")
    if type(cutoff) is not int or cutoff < 1:
        raise ValueError("cutoff must be a positive integer")

    scores = scores.float()
    with torch.no_grad():
        ranks = scores.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
        positions = torch.arange(scores.shape[1], device=scores.device)
        discounts = (positions < cutoff).float()
        if not membership_only:
            discounts = discounts / torch.log2(positions.float() + 2)

        gains = gains.float()
        ideal = (gains.sort(dim=1, descending=True).values * discounts).sum(dim=1)
        preferred = (gains.unsqueeze(2) - gains.unsqueeze(1)).clamp_min(0)
        weights = discounts[ranks]
        changes = preferred * (weights.unsqueeze(2) - weights.unsqueeze(1)).abs()

    losses = F.softplus(scores.unsqueeze(1) - scores.unsqueeze(2))
    return (losses * changes).sum(dim=(1, 2)) / ideal.masked_fill(ideal == 0, 1)
