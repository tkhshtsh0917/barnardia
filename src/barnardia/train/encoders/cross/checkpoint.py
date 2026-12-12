"""Restore a cross-encoder delta against the original base snapshot."""

from pathlib import Path
from typing import Any

import torch


def restore(model: Any, checkpoint: Path) -> None:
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
