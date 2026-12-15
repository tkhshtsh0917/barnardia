"""Bind teacher logits to the exact bytes of an ordered training panel."""

import json
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import torch

from barnardia.rerank.cross_encoder import score
from barnardia.train.encoders.embedding.snapshot import snapshot_digest
from barnardia.train.features.panels import load_panel

from .data import panel_inputs


def write_panel_scores(args: Any, model: Any, tokenizer: Any, length: int, output: Path) -> None:
    """Score only the training split and record the model and effective pair limit."""
    rows, digest = load_panel(args.train_panel)
    queries, documents, labels = panel_inputs(rows)
    logits = score(model, tokenizer, queries, documents, args.batch_size, length, args.device)
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite teacher scores")

    path = output / "train.pt"
    metadata = {
        "format": "panel-v2",
        "panel_sha256": digest,
        "model_sha256": snapshot_digest(args.model),
        "max_length": length,
    }
    torch.save({"metadata": metadata, "scores": logits.reshape(labels.shape).cpu()}, path)
    metadata["scores_sha256"] = sha256(path.read_bytes()).hexdigest()
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def read_panel_scores(directory: Path, digest: str, shape: torch.Size) -> tuple[torch.Tensor, dict]:
    """Validate the complete panel, including text, judgments, IDs and order."""
    metadata = json.loads((directory / "metadata.json").read_bytes())
    if (
        not isinstance(metadata, dict)
        or metadata.get("format") not in ("panel-v1", "panel-v2")
        or metadata.get("panel_sha256") != digest
        or type(metadata.get("max_length")) is not int
        or metadata["max_length"] < 2
        or not isinstance(metadata.get("model_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", metadata["model_sha256"])
    ):
        raise ValueError("teacher metadata does not match the training panel")

    contents = (directory / "train.pt").read_bytes()
    if sha256(contents).hexdigest() != metadata.get("scores_sha256"):
        raise ValueError("teacher scores do not match their digest")

    scores = torch.load(BytesIO(contents), map_location="cpu", weights_only=True)
    if metadata["format"] == "panel-v2":
        expected = {k: v for k, v in metadata.items() if k != "scores_sha256"}
        if not isinstance(scores, dict) or scores.get("metadata") != expected:
            raise ValueError("teacher provenance does not match the saved scores")
        scores = scores.get("scores")

    if (
        not isinstance(scores, torch.Tensor)
        or scores.shape != shape
        or not scores.is_floating_point()
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("invalid teacher scores for the training panel")
    return scores, metadata
