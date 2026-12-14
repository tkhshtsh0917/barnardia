"""Transfer a teacher's panel distribution and aligned sentence probabilities."""

from math import isfinite

import torch
from torch.nn import functional as F


def _validate(student: torch.Tensor, teacher: torch.Tensor, dimensions: int) -> None:
    if student.shape != teacher.shape or student.ndim != dimensions or not student.numel():
        raise ValueError("unaligned evidence predictions")
    if not student.is_floating_point() or not teacher.is_floating_point():
        raise ValueError("expected floating point predictions")
    if not student.isfinite().all() or not teacher.isfinite().all():
        raise ValueError("expected finite evidence predictions")


def distill_evidence_loss(
    output: tuple[torch.Tensor, torch.Tensor],
    teacher_scores: torch.Tensor,
    teacher_retention: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Match document scores and per-intent sentence probabilities on one panel.

    Teacher scores are logits in candidate order. Retention targets are
    independent probabilities in passage and sentence order. A target of
    -1 omits that sentence. At least one aligned target is required.
    """
    scores, keep = output
    _validate(scores, teacher_scores, 1)
    _validate(keep, teacher_retention, 2)
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("expected a finite positive temperature")

    targets = teacher_retention.detach().to(keep.device)
    valid = targets != -1
    if not valid.any() or not ((targets[valid] >= 0) & (targets[valid] <= 1)).all():
        raise ValueError("expected aligned probabilities in [0, 1] or -1")

    teacher = teacher_scores.detach().to(scores.device).float()
    ranking = F.kl_div(
        F.log_softmax(scores.float() / temperature, dim=0),
        F.softmax(teacher / temperature, dim=0),
        reduction="sum",
    )
    extraction = F.binary_cross_entropy_with_logits(keep[valid].float(), targets[valid].float())
    loss = ranking * temperature**2 + extraction
    if not loss.isfinite():
        raise ValueError("nonfinite evidence distillation loss")
    return loss
