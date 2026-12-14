"""Estimate how leaving one passage out changes reader utility."""

import math

import torch
from torch import nn


@torch.no_grad()
def fit_removal_model(
    features: torch.Tensor,
    full_rewards: torch.Tensor,
    omission_rewards: torch.Tensor,
    *,
    ridge: float,
) -> nn.Linear:
    """Fit a CPU ridge regressor to paired omission effects.

    Features have shape [queries, passages, features]. Use one full reward
    per query and one reward per omitted passage. Higher rewards are better.
    A positive prediction favors removing the corresponding passage.
    """
    if features.ndim != 3 or features.numel() == 0:
        raise ValueError("expected a nonempty query-by-passage feature tensor")
    queries, passages, width = features.shape
    if full_rewards.shape != (queries,) or omission_rewards.shape != (queries, passages):
        raise ValueError("expected aligned full and omission rewards")
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")

    x, full, omitted = (
        t.to(device="cpu", dtype=torch.float64) for t in (features, full_rewards, omission_rewards)
    )
    if not all(t.isfinite().all() for t in (x, full, omitted)):
        raise ValueError("expected finite features and rewards")

    effects = (omitted - full[:, None]).reshape(-1)
    x = x.reshape(-1, width)
    mean = x.mean(0)
    centered = x - mean
    gram = centered.T @ centered
    gram.diagonal().add_(ridge)
    weights = torch.linalg.solve(gram, centered.T @ (effects - effects.mean()))

    model = nn.Linear(width, 1, dtype=torch.float64, device="cpu")
    model.weight.copy_(weights[None])
    model.bias.copy_(effects.mean() - mean @ weights)
    if not all(t.isfinite().all() for t in model.parameters()):
        raise ValueError("nonfinite removal model")
    return model.eval()
