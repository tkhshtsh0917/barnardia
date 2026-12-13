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
