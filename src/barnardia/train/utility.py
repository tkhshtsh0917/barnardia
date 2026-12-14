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


def observed_utility_loss(
    logits: torch.Tensor,
    rewards: torch.Tensor,
    observed: torch.Tensor,
    *,
    reference: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Compare measured alternatives within a larger action space.

    Supply matching [queries, actions] matrices and a boolean observation
    mask. Both policies are conditioned on each row's measured actions.
    Every query must have at least two such actions and gets equal weight.
    Unmeasured rewards may be NaN. They receive no probability or gradient.

    This conditional objective cannot infer the value of unseen actions.
    Combine it with a supervised loss over the full panel when possible.
    """
    if (
        logits.ndim != 2
        or not logits.numel()
        or observed.dtype != torch.bool
        or any(t.shape != logits.shape or t.device != logits.device for t in (rewards, observed, reference))
    ):
        raise ValueError("expected aligned matrices and a boolean observation mask")

    counts = observed.sum(dim=1)
    if (counts < 2).any():
        raise ValueError("expected at least two measured actions per query")

    # Group equal lengths so masked-out entries never enter either softmax.
    losses = []
    for width in counts.unique().tolist():
        rows = counts == width
        selected = observed[rows]
        scores, targets, prior = (t[rows][selected].reshape(-1, width) for t in (logits, rewards, reference))
        loss = reader_utility_loss(scores, targets, reference=prior, penalty=penalty)
        losses.append(loss * scores.size(0))

    return torch.stack(losses).sum() / logits.size(0)
