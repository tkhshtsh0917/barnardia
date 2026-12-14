"""Fit a policy over enumerated evidence sets using recorded reader rewards."""

import math

import torch
from torch.nn import functional as F


def reader_utility_loss(
    logits: torch.Tensor,
    rewards: torch.Tensor,
    *,
    reference: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Minimize negative expected reward plus KL divergence from a frozen policy.

    Each row is a query and each column a distinct, evaluated evidence set.
    Both policies take unnormalized logits. No gradient flows through rewards
    or reference logits. All actions need observed outcomes.
    """
    if (
        logits.ndim != 2
        or logits.numel() == 0
        or logits.shape != rewards.shape
        or logits.shape != reference.shape
    ):
        raise ValueError("expected matching nonempty query-by-action matrices")
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("expected a finite nonnegative KL penalty")

    if not logits.is_floating_point() or not reference.is_floating_point():
        raise ValueError("expected floating point policy logits")
    if not all(t.isfinite().all() for t in (logits, rewards, reference)):
        raise ValueError("expected finite logits and rewards")

    log_policy = F.log_softmax(logits, dim=1)
    log_reference = F.log_softmax(reference.detach(), dim=1)
    cost = penalty * (log_policy - log_reference) - rewards.detach()
    loss = (log_policy.exp() * cost).sum(dim=1).mean()
    if not loss.isfinite():
        raise ValueError("nonfinite expected utility loss")
    return loss
