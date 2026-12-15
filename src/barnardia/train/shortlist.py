"""Train a first-stage scorer to retain multiple relevant documents."""

import torch
from torch.nn import functional as F


def shortlist_loss(scores: torch.Tensor, positives: torch.Tensor, k: int) -> torch.Tensor:
    """Encourage the best attainable recall at a shortlist cutoff.

    For p positives and a budget of k, at most k - min(p, k) negatives
    can outrank the last required positive. Compare the strongest min(p, k)
    positives against the next negative using a smooth margin. Each query
    has equal weight. At exact ties the stable input order breaks ties.

    Args:
        scores: Finite floating-point scores shaped [queries, candidates].
        positives: Boolean relevance labels for fully judged candidates.
        k: Number of slots, strictly smaller than the window width.

    Raises:
        ValueError: For invalid inputs or rows lacking either class.
    """
    if scores.ndim != 2 or not scores.numel() or not scores.is_floating_point():
        raise ValueError("expected a nonempty floating score matrix")
    if positives.shape != scores.shape or positives.device != scores.device or positives.dtype != torch.bool:
        raise ValueError("expected boolean labels aligned with scores")
    if type(k) is not int or not 0 < k < scores.size(1):
        raise ValueError("expected a cutoff inside the window")
    if not scores.isfinite().all():
        raise ValueError("expected finite scores")

    counts = positives.sum(dim=1, keepdim=True)
    if ((counts == 0) | (counts == scores.size(1))).any():
        raise ValueError("each query needs both positive and negative candidates")

    required = counts.clamp(max=k)
    values = scores.to(torch.promote_types(scores.dtype, torch.float32))
    negative = values.masked_fill(positives, -torch.inf).sort(descending=True, stable=True).values
    boundary = negative.gather(1, k - required)

    positive = values.masked_fill(~positives, -torch.inf).sort(descending=True, stable=True).values[:, :k]
    active = torch.arange(k, device=scores.device) < required
    gaps = (boundary - positive).masked_fill(~active, 0)
    penalties = F.softplus(gaps).masked_fill(~active, 0)
    # Scale before reducing so a finite mean does not require a representable sum.
    return (penalties / required / scores.size(0)).sum()
