"""Restore a cross-encoder delta against the original base snapshot."""

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification

from .layers import restrict_updates


def load_classifier(path: Path) -> tuple[Any, set[str]]:
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, output_loading_info=True
    )
    if model.config.num_labels != 1:
        raise ValueError(
            f"cross-encoder must return one logit per pair, configured num_labels={model.config.num_labels}"
        )

    return model, set(loading["missing_keys"])


def load_training_model(path: Path, last_layers: int | None = None) -> Any:
    """Reject missing weights that would remain frozen during optimization."""
    model, missing = load_classifier(path)
    model.get_input_embeddings().requires_grad_(False)
    if last_layers is not None:
        restrict_updates(model, last_layers)

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if missing - trainable:
        names = ", ".join(sorted(missing - trainable))
        if last_layers is not None:
            raise ValueError(
                f"cross-encoder snapshot is missing weights frozen by --train-last-layers: {names}"
            )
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


def checkpoint_parameters(model: Any) -> dict[str, torch.nn.Parameter]:
    """Keep every non-embedding parameter, including frozen encoder layers."""
    inputs = model.get_input_embeddings()
    frozen = {inputs} if isinstance(inputs, torch.nn.Parameter) else set(inputs.parameters())
    return {name: p for name, p in model.named_parameters() if p not in frozen}


def restore(model: Any, checkpoint: Path) -> set[str]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(state) != set(checkpoint_parameters(model)):
        raise ValueError("checkpoint does not match the cross-encoder parameters")
    model.load_state_dict(state, strict=False)
    return set(state)
