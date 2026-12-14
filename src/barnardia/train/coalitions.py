"""Attribute measured reader utility to documents in fully evaluated panels."""

from __future__ import annotations

from math import comb

import torch


def exact_shapley(rewards: torch.Tensor) -> torch.Tensor:
    """Average each document's marginal gain over every insertion order.

    Args:
        rewards: Floating point tensor [..., 2**n]. Column m is the outcome
            when bit i of m denotes the presence of document i. Include both
            the empty context and the complete set, keeping presentation
            order fixed within every subset.

    Returns:
        A detached tensor [..., n]. Contributions sum to full minus empty
        reward. The calculation is exponential, so n is capped at 16.

    Raises:
        ValueError: If the panel is invalid or the contributions overflow.
    """
    if not rewards.ndim or not rewards.numel() or not rewards.is_floating_point():
        raise ValueError("expected nonempty floating point reward panels")

    size = rewards.shape[-1]
    count = size.bit_length() - 1
    if size != 1 << count or not 1 <= count <= 16:
        raise ValueError("expected all subsets of 1 to 16 documents")
    if not rewards.isfinite().all():
        raise ValueError("missing or nonfinite reader reward")

    outcomes = rewards.detach()
    masks = torch.arange(size, device=outcomes.device)
    weights = outcomes.new_tensor([1 / (count * comb(count - 1, k)) for k in range(count)])
    # Each bit has the same distribution of subset sizes after its removal.
    coefficients = weights[[m.bit_count() for m in range(size // 2)]]

    values = []
    for i in range(count):
        bit = 1 << i
        without = masks[(masks & bit) == 0]
        delta = outcomes[..., without | bit] - outcomes[..., without]
        values.append((delta * coefficients).sum(dim=-1))

    result = torch.stack(values, dim=-1)
    if not result.isfinite().all():
        raise ValueError("reader contributions overflow")
    return result
