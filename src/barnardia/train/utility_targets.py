"""Compute offline fixed-size UDCG targets for fully labeled reader panels."""

from __future__ import annotations

from math import isfinite

import torch


@torch.no_grad()
def fixed_set_udcg(
    non_abstention: torch.Tensor,
    sufficient: torch.Tensor,
    membership: torch.Tensor,
    *,
    gamma: float = 1 / 3,
) -> torch.Tensor:
    """Evaluate equal-size sets using singleton reader outcomes.

    Args:
        non_abstention: Probabilities [queries, documents] for one reader.
        sufficient: Boolean labels of the same shape for answer-bearing documents.
        membership: Boolean [sets, documents] masks shared across queries.
        gamma: Nonnegative multiplier for distracting documents.

    Returns:
        Detached UDCG values [queries, sets] for offline reward construction.

    Raises:
        ValueError: For invalid probabilities, labels, masks or penalty.

    Exclude questions requiring multiple documents when no singleton can
    answer them. Evaluate their joint reward directly instead.
    """
    if not isfinite(gamma) or gamma < 0:
        raise ValueError("expected a finite nonnegative distraction weight")
    if (
        non_abstention.ndim != 2
        or not non_abstention.numel()
        or not non_abstention.is_floating_point()
        or not ((non_abstention >= 0) & (non_abstention <= 1)).all()
    ):
        raise ValueError("expected singleton probabilities in [0, 1]")
    if sufficient.shape != non_abstention.shape or sufficient.dtype != torch.bool:
        raise ValueError("expected boolean singleton labels aligned with probabilities")
    if (
        membership.ndim != 2
        or not membership.size(0)
        or membership.size(1) != non_abstention.size(1)
        or membership.dtype != torch.bool
    ):
        raise ValueError("expected boolean membership aligned with documents")

    sizes = membership.sum(dim=1)
    if not sizes[0] or not (sizes == sizes[0]).all():
        raise ValueError("expected nonempty sets of the same size")

    labels = sufficient.to(device=non_abstention.device)
    gains = torch.where(labels, non_abstention, -gamma * non_abstention)
    totals = gains @ membership.to(gains).T
    if not totals.isfinite().all():
        raise ValueError("nonfinite set utility")
    return torch.sigmoid(totals / sizes[0].to(device=totals.device))
