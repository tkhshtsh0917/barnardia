"""Construct per-question rewards for abstention and answer verification."""

from __future__ import annotations

import torch


def answer_action_rewards(
    *,
    answerable: torch.Tensor,
    valid_source: torch.Tensor,
    entailed: torch.Tensor,
    complete: torch.Tensor,
    critical_error: torch.Tensor,
) -> torch.Tensor:
    """Return [abstain, answer] rewards for each proposed short answer.

    All inputs are aligned boolean labels, not model predictions.
    Answerability concerns the available panel. Source validity concerns
    the actual citation, including its version. Entailment tests whether
    the source supports the claims. Completeness tests required conditions.
    Mark important factual errors such as inverted negation separately.

    A correct answer scores 1. Missing a condition costs 0.5, an unsupported
    answer costs 1, and a critical error costs 2. Abstaining costs 0.5 when
    an answer is available, otherwise zero. The worst applicable error
    wins. These utility weights are a training choice, not a calibrated risk.
    """
    labels = (answerable, valid_source, entailed, complete, critical_error)
    if not answerable.numel() or any(
        t.shape != answerable.shape or t.device != answerable.device or t.dtype != torch.bool for t in labels
    ):
        raise ValueError("expected matching nonempty boolean answer labels on one device")

    abstain = -0.5 * answerable.float()
    answer = torch.where(complete, 1.0, -0.5)
    answer = answer.masked_fill(~(answerable & valid_source & entailed), -1.0)
    answer = answer.masked_fill(critical_error, -2.0)
    return torch.stack((abstain, answer), dim=-1)
