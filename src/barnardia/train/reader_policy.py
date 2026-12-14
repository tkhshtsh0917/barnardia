"""Learn which reader context to send from fully observed alternatives."""

from collections import defaultdict
from collections.abc import Sequence
from math import isfinite

import torch
from torch import nn

from .utility import reader_utility_loss


def _batches(
    panels: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    groups = defaultdict(list)
    width = None
    for features, rewards in panels:
        if features.ndim != 2 or not features.numel() or rewards.shape != (features.size(0),):
            raise ValueError("expected one feature row and one reward per action")
        if width is not None and width != features.size(1):
            raise ValueError("inconsistent action feature width")
        width = features.size(1)

        values = [t.detach().to(device="cpu", dtype=torch.float32) for t in (features, rewards)]
        if not all(t.isfinite().all() for t in values):
            raise ValueError("expected finite action features and reader rewards")
        if features.size(0) > 1:
            groups[features.size(0)].append(values)

    if not groups:
        raise ValueError("expected at least one query with alternative actions")

    batches = []
    for group in groups.values():
        x, y = zip(*group, strict=True)
        batches.append((torch.stack(x), torch.stack(y)))
    return batches


def fit_reader_policy(
    panels: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    penalty: float,
    steps: int = 100,
    learning_rate: float = 0.03,
) -> nn.Linear:
    """Learn a CPU linear policy from variable-sized sets of reader evaluations.

    Each query supplies an [actions, features] matrix and one measured
    reward per distinct action. Deduplicate identical reader inputs first.
    Single-action queries carry no preference signal. All other queries
    receive equal weight. The KL reference is uniform within each panel.
    At inference, use the action with the highest logit.
    """
    if not isfinite(penalty) or penalty < 0:
        raise ValueError("expected a finite nonnegative KL penalty")
    if type(steps) is not int or steps < 1 or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("expected positive steps and learning rate")

    batches = _batches(panels)
    count = sum(len(x) for x, _ in batches)
    width = batches[0][0].size(-1)
    with torch.random.fork_rng(devices=[]):
        policy = nn.Linear(width, 1, bias=False, device="cpu", dtype=torch.float32)
    nn.init.zeros_(policy.weight)

    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad()
        for features, rewards in batches:
            scores = policy(features).squeeze(-1)
            loss = reader_utility_loss(scores, rewards, reference=torch.zeros_like(scores), penalty=penalty)
            (loss * (len(features) / count)).backward()
        optimizer.step()

    if not policy.weight.isfinite().all():
        raise ValueError("nonfinite reader policy")
    return policy.eval()


def reader_regret_rewards(rewards: torch.Tensor, *, worst_weight: float) -> torch.Tensor:
    """Score actions by their shortfall from each reader's best observed reward.

    Rows are readers, columns are distinct actions for one query. Use a
    shared reward scale. A weight of zero centers the mean reward, while
    one minimizes the largest shortfall across readers. A reader that
    abstains on every action has zero regret for every action.
    """
    if (
        rewards.ndim != 2
        or not rewards.numel()
        or not rewards.is_floating_point()
        or not rewards.isfinite().all()
    ):
        raise ValueError("expected a finite reader by action reward matrix")
    if not isfinite(worst_weight) or not 0 <= worst_weight <= 1:
        raise ValueError("expected a worst-case weight in [0, 1]")

    centered = rewards - rewards.amax(dim=1, keepdim=True)
    combined = torch.lerp(centered.mean(dim=0), centered.amin(dim=0), worst_weight)
    if not combined.isfinite().all():
        raise ValueError("reader regret overflow")
    return combined
