"""Relative ranking losses for fully judged, fixed-width candidate panels."""

from __future__ import annotations

import math

import torch


def _gaps(scores: torch.Tensor, gains: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if scores.ndim != 2 or not scores.numel() or scores.shape != gains.shape:
        raise ValueError("expected matching nonempty query-by-candidate matrices")
    if not scores.is_floating_point() or not scores.isfinite().all():
        raise ValueError("expected finite floating scores")
    if gains.is_complex() or not gains.isfinite().all() or (gains < 0).any():
        raise ValueError("expected fully judged nonnegative gains")

    preferred = gains.unsqueeze(2) > gains.unsqueeze(1)
    if not preferred.any(dim=(1, 2)).all():
        raise ValueError("each query needs at least one strict preference")

    values = scores.float() if scores.element_size() < 4 else scores
    return values.unsqueeze(2) - values.unsqueeze(1), preferred


def _average(losses: torch.Tensor, preferred: torch.Tensor) -> torch.Tensor:
    total = losses.masked_fill(~preferred, 0).sum(dim=(1, 2))
    return (total / preferred.sum(dim=(1, 2))).mean()


def pairwise_hinge(scores: torch.Tensor, gains: torch.Tensor, *, margin: float = 1.0) -> torch.Tensor:
    """Average strict preference violations per query, excluding gain ties.

    Raises:
        ValueError: For invalid panels, constant gains or a nonpositive margin.
    """
    if type(margin) not in (int, float) or not math.isfinite(margin) or margin <= 0:
        raise ValueError("expected a positive finite margin")

    gaps, preferred = _gaps(scores, gains)
    return _average((margin - gaps).relu(), preferred)


def margin_mse(scores: torch.Tensor, gains: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Match frozen teacher gaps for pairs with different judged gains.

    The teacher gap keeps its sign even when the teacher disagrees with
    the judgments. Supply logits on a comparable scale.

    Raises:
        ValueError: For invalid panels, constant gains or invalid teacher scores.
    """
    gaps, preferred = _gaps(scores, gains)
    if teacher.shape != scores.shape or not teacher.is_floating_point() or not teacher.isfinite().all():
        raise ValueError("expected matching finite floating teacher scores")

    target = teacher.detach().to(gaps)
    difference = gaps - (target.unsqueeze(2) - target.unsqueeze(1))
    return _average(difference.square(), preferred)
