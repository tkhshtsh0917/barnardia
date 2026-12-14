"""Compare candidate evidence pairs against a retained baseline."""

import math

import torch
from torch import nn


class PairRouter(nn.Module):
    """Score alternatives relative to the uncorrected pair at position zero.

    Input features have shape [queries, options, width]. Include signals
    available before generation, e.g. prior score loss and passage overlap.
    Each option shares a scorer conditioned on the baseline. The first
    logit is always zero. Deduplicate options and mask padding in the loss.
    """

    def __init__(self, width: int, hidden: int = 16) -> None:
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, hidden)):
            raise ValueError("expected positive feature and hidden widths")

        self.width = width
        self.score = nn.Sequential(nn.Linear(width * 2, hidden), nn.GELU(), nn.Linear(hidden, 1, bias=False))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one relative logit per pair without aggregating across alternatives."""
        if (
            features.ndim != 3
            or not features.numel()
            or features.size(2) != self.width
            or not features.is_floating_point()
            or not features.isfinite().all()
        ):
            raise ValueError("expected finite query-by-option features with the configured width")

        baseline = features[:, :1]
        inputs = torch.cat((features, features - baseline), dim=-1)
        values = self.score(inputs).squeeze(-1)
        logits = values - values[:, :1]
        if not logits.isfinite().all():
            raise ValueError("nonfinite routing logits")

        return logits


def choose_pair_option(logits: torch.Tensor, *, margin: float = 0.0) -> int:
    """Return an option index, requiring a strict improvement over the baseline.

    Supply one query without padding. A nonnegative margin in logit units
    controls how much evidence is needed to replace the baseline.
    """
    if type(margin) not in (float, int) or not math.isfinite(margin) or margin < 0:
        raise ValueError("expected a finite nonnegative margin")
    if (
        logits.ndim != 1
        or not logits.numel()
        or not logits.is_floating_point()
        or not logits.isfinite().all()
    ):
        raise ValueError("expected a nonempty vector of finite logits")

    best = int(logits.argmax())
    return best if logits[best].item() - logits[0].item() > margin else 0
