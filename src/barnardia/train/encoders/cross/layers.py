"""Restrict updates to a suffix of the encoder and the classification head."""

from torch import nn


def _blocks(base: nn.Module) -> nn.ModuleList:
    """Find an ordered transformer stack without guessing from parameter names."""
    encoder = getattr(base, "encoder", None)
    stacks = [
        stack
        for stack in (getattr(base, "layers", None), getattr(encoder, "layer", None))
        if isinstance(stack, nn.ModuleList) and len(stack)
    ]
    if len(stacks) != 1:
        raise ValueError("--train-last-layers requires one layers or encoder.layer stack")

    return stacks[0]


def restrict_updates(model: nn.Module, count: int) -> None:
    """Limit the trainable backbone parameters, preserving existing freezes."""
    if type(count) is not int or count < 0:
        raise ValueError("--train-last-layers must be a nonnegative integer")

    base = model.base_model
    selected = set()
    if count:
        layers = _blocks(base)
        if count > len(layers):
            raise ValueError(f"--train-last-layers exceeds the encoder depth ({len(layers)})")

        selected = set(layers[-count:].parameters())
        if selected.intersection(layers[:-count].parameters()):
            raise ValueError("encoder blocks share parameters across the requested boundary")

    for parameter in base.parameters():
        if parameter not in selected:
            parameter.requires_grad_(False)

    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("--train-last-layers leaves no trainable parameters")
