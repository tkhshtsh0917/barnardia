"""Optimize evidence presentation and answer acceptance from the same observations."""

import math

import torch
from torch.nn import functional as F


def _policy_and_kl(logits: torch.Tensor, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    for tensor in (logits, reference):
        if not tensor.is_floating_point() or not tensor.isfinite().all():
            raise ValueError("expected finite floating point policy logits")

    log_p = F.log_softmax(logits, dim=-1)
    log_ref = F.log_softmax(reference.detach(), dim=-1)
    probability = log_p.exp()
    divergence = (probability * (log_p - log_ref)).sum(dim=-1)
    return probability, divergence


def joint_reader_loss(
    presentation: torch.Tensor,
    decisions: torch.Tensor,
    *,
    evidence_reward: torch.Tensor,
    answer_rewards: torch.Tensor,
    presentation_reference: torch.Tensor,
    decision_reference: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Optimize ordered panels and conditional answer decisions jointly.

    Presentation logits and evidence rewards have shape [queries, panels].
    Decision logits and answer rewards have shape [queries, panels, questions, 2],
    with abstention first. Each reference matches its corresponding logits.
    All panels require observed outcomes. For a missing proposal, repeat its
    abstention reward and use identical fixed logits for policy and reference.

    The value of a panel is its evidence reward plus mean conditional utility.
    Regularize both policies toward their references with the same KL weight.
    Only the two policy inputs receive gradients.
    """
    if presentation.ndim != 2 or decisions.ndim != 4 or decisions.shape[:2] != presentation.shape:
        raise ValueError("expected aligned query and panel axes")
    if decisions.shape[-1] != 2 or not decisions.numel():
        raise ValueError("expected nonempty abstain and answer pairs")
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("expected a finite nonnegative KL penalty")

    for logits, reward, reference in (
        (presentation, evidence_reward, presentation_reference),
        (decisions, answer_rewards, decision_reference),
    ):
        if reward.shape != logits.shape or reference.shape != logits.shape:
            raise ValueError("reward and reference shapes must match the policy")
        if any(t.device != presentation.device for t in (logits, reward, reference)):
            raise ValueError("expected tensors on a single device")
        if not reward.is_floating_point() or not reward.isfinite().all():
            raise ValueError("expected finite floating point rewards")

    panels, panel_kl = _policy_and_kl(presentation, presentation_reference)
    actions, action_kl = _policy_and_kl(decisions, decision_reference)
    utility = (actions * answer_rewards.detach()).sum(dim=-1) - penalty * action_kl
    value = evidence_reward.detach() + utility.mean(dim=-1)

    loss = (penalty * panel_kl - (panels * value).sum(dim=-1)).mean()
    if not loss.isfinite():
        raise ValueError("nonfinite joint loss")

    return loss
