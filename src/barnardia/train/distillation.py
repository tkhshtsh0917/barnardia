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
    centered = scores - scores.mean(dim=1, keepdim=True)
    scaled = centered / scores.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    return softmax(scaled, dim=1)
