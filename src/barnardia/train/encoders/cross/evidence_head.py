"""Learn ranking and extraction jointly on a small, fully judged panel."""

from functools import lru_cache
from itertools import combinations
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F

from barnardia.train.objectives import listwise_loss

from .evidence_features import EvidenceFeatures


class EvidenceHead(nn.Module):
    """Share one projection between contextual tokens and document representations."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU())
        self.residual = nn.Linear(48, 1)
        self.keep = nn.Linear(97, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, features: EvidenceFeatures) -> tuple[torch.Tensor, torch.Tensor]:
        """Return panel rank logits and intent-by-sentence retention logits."""
        documents = self.project(features.documents)
        scores = features.logits + self.residual(documents).squeeze(-1)
        sentences = self.project(features.sentences)
        context = torch.cat(
            (sentences, documents[:, features.owners], scores[:, features.owners, None]), dim=-1
        )

        return scores.logsumexp(0), self.keep(context).squeeze(-1)


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _subsets(width: int, size: int) -> torch.Tensor:
    return torch.tensor(list(combinations(range(width), size)))


def coverage_loss(scores: torch.Tensor, support: torch.Tensor, size: int) -> torch.Tensor:
    """Negative log probability of all sets attaining maximum summed intent coverage."""
    if scores.ndim != 1 or not scores.is_floating_point() or not scores.isfinite().all():
        raise ValueError("expected a finite vector of rank logits")
    if type(size) is not int or not 1 <= size <= scores.numel() <= 16:
        raise ValueError("expected a valid set size within at most 16 candidates")
    if support.ndim != 2 or not support.numel() or support.size(1) != scores.numel():
        raise ValueError("expected intent by candidate support")
    if not ((support == 0) | (support == 1)).all():
        raise ValueError("expected fully judged binary support")

    indices = _subsets(scores.numel(), size).to(scores.device)
    logits = scores.float()[indices].sum(-1)
    counts = support[:, indices].bool().any(-1).sum(0)
    optimal = logits[counts == counts.max()]
    return logits.logsumexp(0) - optimal.logsumexp(0)


def evidence_loss(
    output: tuple[torch.Tensor, torch.Tensor],
    support: torch.Tensor,
    retention: torch.Tensor,
    *,
    size: int,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    positive_weight: float = 1.0,
) -> torch.Tensor:
    """Combine listwise relevance, optimal-set coverage and sentence supervision.

    Supply fully judged binary support and sentence labels for each intent.
    Panels without relevant documents contribute only the retention loss.
    """
    if len(weights) != 3 or not all(isfinite(w) and w >= 0 for w in weights) or not any(weights):
        raise ValueError("expected three nonnegative weights with at least one positive")
    if not isfinite(positive_weight) or positive_weight <= 0:
        raise ValueError("expected a finite positive class weight")

    scores, keep = output
    coverage = coverage_loss(scores, support, size)
    if keep.ndim != 2 or keep.shape != retention.shape or keep.size(0) != support.size(0) or not keep.numel():
        raise ValueError("expected matching intent by sentence tensors")
    if (
        not keep.is_floating_point()
        or not keep.isfinite().all()
        or not ((retention == 0) | (retention == 1)).all()
    ):
        raise ValueError("expected finite sentence logits and binary retention labels")

    gains = support.float().amax(0)
    relevance = listwise_loss(scores[None], gains[None]) if gains.any() else scores.sum() * 0
    extraction = F.binary_cross_entropy_with_logits(
        keep.float(), retention.float(), pos_weight=keep.float().new_tensor(positive_weight)
    )
    loss = weights[0] * relevance + weights[1] * coverage + weights[2] * extraction
    if not loss.isfinite():
        raise ValueError("nonfinite evidence loss")
    return loss
