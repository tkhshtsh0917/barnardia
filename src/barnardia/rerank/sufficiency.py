"""Blend a frozen classifier with a linear answer-sufficiency projection."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from barnardia.train.encoders.embedding.snapshot import snapshot_digest
from barnardia.train.sufficiency import AnswerSufficiency

FORMAT = "barnardia.sufficiency-fusion.v1"


def _validate(weight: float, projection: torch.Tensor, width: int) -> None:
    if type(weight) not in (int, float) or not 0 < weight < 1:
        raise ValueError("fusion weight must be between zero and one, exclusive")
    if (
        not isinstance(projection, torch.Tensor)
        or projection.shape != (width + 1,)
        or projection.dtype != torch.float64
        or not projection.float().isfinite().all()
    ):
        raise ValueError("invalid sufficiency projection")


def export_sufficiency(
    head: AnswerSufficiency, snapshot: Path, output: Path, *, max_length: int, weight: float
) -> None:
    """Bind a fitted classifier-input head to a local snapshot and effective token limit."""
    if type(max_length) is not int or max_length < 1:
        raise ValueError("expected a positive token limit")
    if not head.scale.isfinite().all() or (head.scale <= 0).any():
        raise ValueError("expected finite positive feature scales")

    # Absorb fixed training statistics, keeping per-window normalization for inference.
    coefficients = head.weight[:-1] / head.scale
    bias = head.weight[-1] - head.mean @ coefficients
    projection = torch.cat((coefficients, bias.view(1))).double().cpu().detach()
    _validate(weight, projection, head.mean.numel())

    data = dict(
        format=FORMAT,
        max_length=max_length,
        model_sha256=snapshot_digest(snapshot),
        weight=weight,
        projection=projection,
    )
    with TemporaryDirectory(dir=output.parent.resolve(strict=True)) as directory:
        staged = Path(directory) / "fusion.pt"
        torch.save(data, staged)
        output.hardlink_to(staged)


class SufficiencyFusion(nn.Module):
    """Project on the encoder device and transfer just two logits per candidate."""

    def __init__(self, data: dict, width: int):
        super().__init__()
        projection = data.get("projection")
        _validate(data.get("weight"), projection, width)
        self.weight = data["weight"]
        self.register_buffer("projection", projection.float())

    def forward(self, features: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        auxiliary = nn.functional.linear(
            features.float(), self.projection[:-1].view(1, -1), self.projection[-1:]
        )
        pair = torch.cat((logits.float(), auxiliary), dim=1).cpu().double()
        if not pair.isfinite().all():
            raise ValueError("nonfinite fusion logits")

        # Match the clipped probability-to-logit conversion used during development.
        pair[:, 1] = torch.logit(pair[:, 1].sigmoid().clamp(1e-10, 1 - 1e-10))
        centered = pair - pair.mean(0)
        normalized = centered / pair.std(0, correction=0).clamp_min(1e-8)
        return torch.lerp(normalized[:, 0], normalized[:, 1], self.weight)
