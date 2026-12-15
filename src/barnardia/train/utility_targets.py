"""Compute offline fixed-size UDCG targets for fully labeled reader panels."""

from __future__ import annotations

from math import isfinite

import torch


def _validate_singletons(non_abstention: torch.Tensor, sufficient: torch.Tensor, gamma: float) -> None:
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
    _validate_singletons(non_abstention, sufficient, gamma)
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


@torch.no_grad()
def position_weighted_utility(
    non_abstention: torch.Tensor,
    sufficient: torch.Tensor,
    weights: torch.Tensor,
    *,
    gamma: float = 1 / 3,
) -> torch.Tensor:
    """Apply a position prior to ordered singleton gains for offline experiments.

    Inputs are aligned [examples, positions] probabilities and boolean labels.
    Supply one nonnegative weight per position. Weights are normalized before
    the sigmoid. Equal weights recover the fixed-set target for the full row.
    Nonuniform weights define an experimental extension. Estimate them on
    development data or use them for sensitivity checks.
    """
    _validate_singletons(non_abstention, sufficient, gamma)
    if (
        weights.shape != (non_abstention.size(1),)
        or not weights.is_floating_point()
        or not weights.isfinite().all()
        or (weights < 0).any()
        or not (weights > 0).any()
    ):
        raise ValueError("expected nonnegative finite weights with positive mass")

    dtype = torch.promote_types(non_abstention.dtype, torch.float32)
    relative = (weights / weights.max()).to(device=non_abstention.device, dtype=dtype)
    normalized = relative / relative.sum()
    gains = torch.where(sufficient.to(non_abstention.device), non_abstention, -gamma * non_abstention)
    total = (gains * normalized).sum(dim=1)
    if not total.isfinite().all():
        raise ValueError("nonfinite position-weighted utility")
    return total.sigmoid()


@torch.no_grad()
def citation_adjusted_utility(
    non_abstention: torch.Tensor,
    sufficient: torch.Tensor,
    weights: torch.Tensor,
    incorrect_citation: torch.Tensor,
    *,
    penalty: float,
    gamma: float = 1 / 3,
) -> torch.Tensor:
    """Subtract an observed citation error cost from position-weighted utility.

    Supply one boolean per response, false for an abstention. Score only
    judged responses. This offline diagnostic can be negative and uses
    information unavailable when selecting documents.
    """
    if type(penalty) not in (float, int) or not isfinite(penalty) or penalty < 0:
        raise ValueError("expected a finite nonnegative citation penalty")

    base = position_weighted_utility(non_abstention, sufficient, weights, gamma=gamma)
    if incorrect_citation.shape != base.shape or incorrect_citation.dtype != torch.bool:
        raise ValueError("expected one boolean citation error per response")

    result = base - penalty * incorrect_citation.to(base)
    if not result.isfinite().all():
        raise ValueError("nonfinite citation-adjusted utility")
    return result
