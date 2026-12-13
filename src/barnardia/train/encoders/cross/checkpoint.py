"""Restore a cross-encoder delta against the original base snapshot."""

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification


def load_classifier(path: Path) -> tuple[Any, set[str]]:
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, output_loading_info=True
    )
    if model.config.num_labels != 1:
        raise ValueError(
            f"cross-encoder must return one logit per pair, configured num_labels={model.config.num_labels}"
        )

    return model, set(loading["missing_keys"])


def load_training_model(path: Path) -> Any:
    """Freeze the embeddings and reject missing weights the delta cannot supply."""
    model, missing = load_classifier(path)
    model.get_input_embeddings().requires_grad_(False)
    saved = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if missing - saved:
        names = ", ".join(sorted(missing - saved))
        raise ValueError(f"cross-encoder snapshot is missing weights not saved by training: {names}")
    return model


def load_inference_model(path: Path, checkpoint: Path | None = None) -> Any:
    """Load a complete single-logit classifier, with an optional training delta."""
    model, missing = load_classifier(path)
    if checkpoint is not None:
        missing -= restore(model, checkpoint)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"cross-encoder snapshot is missing inference weights: {names}")

    return model


def restore(model: Any, checkpoint: Path) -> set[str]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = {name for name, _ in model.named_parameters()}
    frozen = {
        name
        for name, parameter in model.named_parameters()
        if parameter is model.get_input_embeddings().weight
    }
    # The training recipe freezes the input embeddings and stores every other parameter.
    if set(state) != expected - frozen:
        raise ValueError("checkpoint does not match the cross-encoder parameters")
    model.load_state_dict(state, strict=False)
    return set(state)
