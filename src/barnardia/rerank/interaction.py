"""Learn a bounded score correction on a small set of finalists."""

import torch
from torch import nn


class FinalistHead(nn.Module):
    """Correct final logits with optional interactions between pairs of candidates.

    Inputs are two aligned floating matrices of shape [queries, finalists].
    The correction is initialized to zero. The pair branch uses quadratic
    memory in the number of finalists, so apply it after shortlisting.
    """

    def __init__(self, *, interactions: bool = True):
        super().__init__()
        self.pairs = nn.Sequential(nn.Linear(2, 8), nn.Tanh()) if interactions else None
        self.project = nn.Sequential(nn.Linear(10 if interactions else 2, 16), nn.Tanh())
        self.output = nn.Linear(16, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, prior: torch.Tensor, final: torch.Tensor) -> torch.Tensor:
        """Return the final scores plus a learned correction of at most one per item."""
        if prior.ndim != 2 or not prior.numel() or prior.shape != final.shape:
            raise ValueError("expected aligned nonempty score matrices")
        if prior.device != final.device or prior.device != self.output.weight.device:
            raise ValueError("expected scores and head on the same device")
        if not prior.is_floating_point() or not final.is_floating_point():
            raise ValueError("expected floating point scores")

        scores = torch.stack((prior, final), dim=-1).to(self.output.weight.dtype)
        if not scores.isfinite().all():
            raise ValueError("expected finite scores in the head precision")

        features = scores
        if self.pairs is not None:
            differences = scores.unsqueeze(2) - scores.unsqueeze(1)
            if not differences.isfinite().all():
                raise ValueError("expected finite pair differences")
            context = self.pairs(differences).mean(dim=2)
            features = torch.cat((scores, context), dim=-1)

        correction = self.output(self.project(features)).squeeze(-1).tanh()
        # Promote half-precision logits before adding. At large magnitudes even
        # the next representable value can exceed the allowed correction.
        updated = final.to(torch.promote_types(final.dtype, torch.float32)) + correction
        return torch.where((updated - final).abs() > 1, final, updated)
