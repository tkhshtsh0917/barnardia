"""Policy updates from reader feedback on sampled ranking prefixes."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def _validate(rows: torch.Tensor, shape: torch.Size) -> None:
    if rows.shape != shape or not rows.is_floating_point() or not rows.isfinite().all():
        raise ValueError("expected finite floating point values of the same shape")


@torch.no_grad()
def prefix_advantages(
    rewards: torch.Tensor,
    baseline: torch.Tensor,
    *,
    discount: float = 1.0,
    trace_decay: float = 0.95,
) -> torch.Tensor:
    """Compute unnormalized GAE with zero terminal value.

    Supply [queries, steps] rewards for each sampled prefix. Each baseline
    entry is the frozen reference's reward at the same prefix length, from
    its own greedy ranking. Pass absolute rewards or increments consistently.
    """
    if rewards.ndim != 2 or not rewards.numel():
        raise ValueError("expected a nonempty batch of prefix rewards")
    if not (0 <= discount <= 1 and 0 <= trace_decay <= 1):
        raise ValueError("expected discount and trace decay in [0, 1]")

    _validate(rewards, rewards.shape)
    _validate(baseline, rewards.shape)
    values = baseline.to(rewards)
    result = rewards - values
    result[:, :-1] += discount * values[:, 1:]

    for step in reversed(range(rewards.size(1) - 1)):
        result[:, step] += discount * trace_decay * result[:, step + 1]

    if not result.isfinite().all():
        raise ValueError("nonfinite prefix advantage")
    return result


def _available(actions: torch.Tensor, width: int) -> torch.Tensor:
    if actions.dtype != torch.long or not ((actions >= 0) & (actions < width)).all():
        raise ValueError("expected in-range int64 document positions")

    selected = F.one_hot(actions, width)
    counts = selected.cumsum(dim=1)
    if (counts > 1).any():
        raise ValueError("cannot select a document twice")

    return counts == selected


def _log_policy(logits: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
    # Replace excluded log probabilities before taking differences in the KL.
    normalized = F.log_softmax(logits.masked_fill(~available, -torch.inf), dim=-1)
    return normalized.masked_fill(~available, 0.0)


def clipped_rerank_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    *,
    rollout: torch.Tensor,
    reference: torch.Tensor,
    clip: float = 0.2,
    penalty: float = 0.05,
) -> torch.Tensor:
    """Minimize clipped policy loss with exact conditional KL to a fixed policy.

    All three logit tensors are finite [queries, steps, documents] scores
    conditioned on the *same sampled prefixes*. Supply the scores that
    generated the sample as rollout, even when reusing a batch for updates.
    Actions and advantages are [queries, steps]. Positions are zero-based
    in the original panel. Previously selected documents are masked here.
    Only current logits receive gradients.
    """
    if logits.ndim != 3 or not logits.numel() or actions.shape != logits.shape[:2]:
        raise ValueError("expected panel scores and one action per query and step")
    if logits.size(1) > logits.size(2):
        raise ValueError("more steps than documents")
    if not (0 < clip < 1 and math.isfinite(penalty) and penalty >= 0):
        raise ValueError("invalid clipping threshold or KL penalty")

    for scores in (logits, rollout, reference):
        _validate(scores, logits.shape)
    _validate(advantages, actions.shape)

    actions = actions.to(device=logits.device)
    available = _available(actions, logits.size(-1))
    current = _log_policy(logits, available)
    old = _log_policy(rollout.detach().to(logits), available)
    prior = _log_policy(reference.detach().to(logits), available)

    change = (current - old).gather(2, actions.unsqueeze(2)).squeeze(2)
    ratio = change.exp()
    weight = advantages.detach().to(logits)
    gain = torch.minimum(ratio * weight, ratio.clamp(1 - clip, 1 + clip) * weight)
    kl = (current.exp() * (current - prior)).sum(dim=-1)
    loss = (penalty * kl - gain).mean()
    if not ratio.isfinite().all() or not loss.isfinite():
        raise ValueError("nonfinite reranking policy update")
    return loss
