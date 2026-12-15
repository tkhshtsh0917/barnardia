"""Find high-ranking distractor candidates for offline review."""

from __future__ import annotations

import torch


@torch.no_grad()
def outranking_candidates(
    scores: torch.Tensor, positives: torch.Tensor, *, eligible: torch.Tensor | None = None
) -> torch.Tensor:
    """Mark eligible nonpositives scoring strictly above the best known positive.

    Inputs are aligned query-by-document matrices. Eligibility controls
    which nonpositives may be mined. Known positives always serve as anchors.
    A row without a known positive yields no candidates. Ties do not count.

    Treat the result as a review queue. Incomplete judgments can hide valid
    alternative answers among the flagged documents.
    """
    if scores.ndim != 2 or not scores.numel() or not scores.is_floating_point():
        raise ValueError("expected a nonempty floating score matrix")
    if not scores.isfinite().all():
        raise ValueError("expected finite scores")

    masks = (positives,) if eligible is None else (positives, eligible)
    if any(
        mask.shape != scores.shape or mask.device != scores.device or mask.dtype != torch.bool
        for mask in masks
    ):
        raise ValueError("expected aligned boolean masks on the score device")

    best = scores.masked_fill(~positives, -torch.inf).amax(dim=1, keepdim=True)
    flagged = positives.any(dim=1, keepdim=True) & (scores > best)
    return flagged if eligible is None else flagged & eligible
