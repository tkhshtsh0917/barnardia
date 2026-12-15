"""Learn a bounded score correction on a small set of finalists."""

import torch
from torch import nn


def _similarities(vectors: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    if vectors.ndim != 3 or vectors.shape[:2] != scores.shape[:2] or not vectors.shape[-1]:
        raise ValueError("expected one vector per finalist")
    if not vectors.is_floating_point() or vectors.device != scores.device:
        raise ValueError("expected floating vectors on the score device")

    values = vectors.to(torch.promote_types(vectors.dtype, torch.float32))
    lengths = values.norm(dim=-1, keepdim=True)
    if not (lengths.isfinite() & (lengths > 0)).all():
        raise ValueError("expected finite nonzero vector norms")

    unit = values / lengths
    return (unit @ unit.transpose(1, 2)).to(scores.dtype).unsqueeze(-1)


class FinalistHead(nn.Module):
    """Correct final logits with optional interactions between pairs of candidates.

    Inputs are two aligned floating matrices of shape [queries, finalists].
    The correction is initialized to zero. The pair branch uses quadratic
    memory in the number of finalists, so apply it after shortlisting.
    """

    def __init__(self, *, interactions: bool = True, semantic: bool = False):
        super().__init__()
        if semantic and not interactions:
            raise ValueError("semantic features require interactions")
        self.semantic = semantic
        self.pairs = nn.Sequential(nn.Linear(3 if semantic else 2, 8), nn.Tanh()) if interactions else None
        self.project = nn.Sequential(nn.Linear(10 if interactions else 2, 16), nn.Tanh())
        self.output = nn.Linear(16, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(
        self, prior: torch.Tensor, final: torch.Tensor, vectors: torch.Tensor | None = None
    ) -> torch.Tensor:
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

        if self.semantic != (vectors is not None):
            raise ValueError("provide vectors exactly when semantic features are enabled")

        features = scores
        if self.pairs is not None:
            differences = scores.unsqueeze(2) - scores.unsqueeze(1)
            if not differences.isfinite().all():
                raise ValueError("expected finite pair differences")
            if vectors is not None:
                differences = torch.cat((differences, _similarities(vectors, scores)), dim=-1)
            context = self.pairs(differences).mean(dim=2)
            features = torch.cat((scores, context), dim=-1)

        correction = self.output(self.project(features)).squeeze(-1).tanh()
        # Promote half-precision logits before adding. At large magnitudes even
        # the next representable value can exceed the allowed correction.
        updated = final.to(torch.promote_types(final.dtype, torch.float32)) + correction
        return torch.where((updated - final).abs() > 1, final, updated)
