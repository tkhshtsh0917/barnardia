"""Match teacher scores to candidate manifests and prepare distillation targets."""

from pathlib import Path

import torch
from torch.nn.functional import softmax

from .encoders.cross.data import validate_window_manifest


def read_teacher(features: Path, directory: Path, name: str) -> torch.Tensor:
    data = torch.load(features / f"{name}.pt", weights_only=True)
    validate_window_manifest(data)
    teacher = torch.load(directory / f"{name}.pt", weights_only=True)
    scores = teacher["scores"].float()
    if (
        teacher["qids"] != data["qids"]
        or teacher["doc_ids"] != data["doc_ids"]
        or scores.shape != data["labels"].shape
        or not torch.isfinite(scores).all()
    ):
        raise ValueError(f"teacher scores do not match the feature manifest for {name}")
    return scores


def teacher_distribution(scores: torch.Tensor) -> torch.Tensor:
    """Build frozen targets without overflowing on finite float32 logits."""
    logits = scores.detach().to(torch.float64)
    spread, mean = torch.std_mean(logits, dim=1, unbiased=False, keepdim=True)
    standardized = (logits - mean) / spread.clamp_min(1e-4)
    targets = softmax(standardized, dim=1).to(dtype=scores.dtype)
    if not torch.isfinite(targets).all():
        raise ValueError("teacher scores produced non-finite distillation targets")

    return targets


def top_set_distribution(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Split probability equally between the winner and the rest of the top k.

    Use ordinal teacher outputs without assuming that their gaps are logits.
    Ties retain panel order, matching the serving path.
    """
    if scores.ndim != 2 or type(k) is not int or not 2 <= k <= scores.size(1):
        raise ValueError("expected a score matrix and k between two and the panel width")
    if not scores.isfinite().all():
        raise ValueError("expected finite teacher scores")

    order = scores.detach().argsort(dim=1, descending=True, stable=True)
    targets = torch.zeros_like(scores, dtype=torch.float32)
    targets.scatter_(1, order[:, :1], 0.5)
    targets.scatter_(1, order[:, 1:k], 0.5 / (k - 1))
    return targets


def replace_suspect_negatives(teacher: torch.Tensor, *, only_reversals: bool = False) -> torch.Tensor:
    """Select a training window with one reserve negative per query.

    Columns are the positive, current negatives, then a reserve negative.
    Replace the highest-scoring current negative, breaking ties from the left.
    Set only_reversals to replace it only if it ties or outranks the positive.
    The teacher flags candidates for review and cannot certify their labels.

    Returns:
        Column indices for gathering matching features, scores and labels.
    """
    if teacher.ndim != 2 or teacher.size(0) == 0 or teacher.size(1) < 3:
        raise ValueError("expected a positive, current negatives and a reserve")
    if not teacher.is_floating_point() or not teacher.isfinite().all():
        raise ValueError("expected finite floating teacher scores")

    rows, width = teacher.shape
    columns = torch.arange(width - 1, device=teacher.device).expand(rows, -1)
    score, index = teacher[:, 1:-1].max(dim=1, keepdim=True)
    replace = columns == index + 1
    if only_reversals:
        replace &= score >= teacher[:, :1]

    return columns.masked_fill(replace, width - 1)
