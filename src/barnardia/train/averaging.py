"""Combine compatible CPU checkpoints without changing inference geometry."""

from collections.abc import Mapping, Sequence

import torch


@torch.no_grad()
def average_weights(states: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Average floating parameters from runs sharing a base model and parameter layout.

    Pass CPU parameter dictionaries only. Keep integer buffers and optimizer state
    separate. Matching shapes cannot verify a common initialization or tokenizer.
    """
    if not states or not states[0]:
        raise ValueError("expected at least one nonempty state")
    if any(state.keys() != states[0].keys() for state in states):
        raise ValueError("inconsistent parameter names")

    result = {}
    for name, reference in states[0].items():
        total = None
        for state in states:
            value = state[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.device.type != "cpu"
                or value.layout != torch.strided
                or not value.is_floating_point()
                or value.dtype != reference.dtype
                or value.shape != reference.shape
                or not value.isfinite().all()
            ):
                raise ValueError(f"incompatible or nonfinite parameter: {name}")

            term = value.double() / len(states)
            total = term if total is None else total + term

        averaged = total.to(reference.dtype)
        if not averaged.isfinite().all():
            raise ValueError(f"nonfinite mean: {name}")
        result[name] = averaged

    return result
