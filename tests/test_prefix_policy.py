"""Reader-prefix credit assignment and sampling without replacement."""

import math

import pytest
import torch

from barnardia.train.prefix_policy import clipped_rerank_loss, prefix_advantages


def test_terminal_prefix_and_discounted_returns() -> None:
    rewards = torch.tensor([[1.0, 2.0, 4.0]], requires_grad=True)
    reference = torch.tensor([[2.0, 3.0, 1.0]], requires_grad=True)

    returns = prefix_advantages(rewards, reference, discount=0.5, trace_decay=1)
    torch.testing.assert_close(returns, torch.tensor([[1.0, 1.0, 3.0]]))
    residuals = prefix_advantages(rewards, reference, discount=0.5, trace_decay=0)
    torch.testing.assert_close(residuals, torch.tensor([[0.5, -0.5, 3.0]]))
    assert not returns.requires_grad


def test_excludes_previous_choices_from_both_distributions() -> None:
    current = torch.tensor([[[0.0, 0, 0], [90, 0, 0]]], requires_grad=True)
    old = torch.zeros_like(current, requires_grad=True)
    reference = torch.tensor([[[0.0, 0, 0], [-90, math.log(3), 0]]], requires_grad=True)
    advantages = torch.tensor([[0.0, 1.0]], requires_grad=True)

    loss = clipped_rerank_loss(
        current, torch.tensor([[0, 1]]), advantages, rollout=old, reference=reference, penalty=1
    )
    assert loss.item() == pytest.approx((0.5 * math.log(4 / 3) - 1) / 2)
    loss.backward()

    assert current.grad[0, 1, 0] == 0
    assert current.grad[0, 1, 1] < 0
    assert old.grad is reference.grad is advantages.grad is None


@pytest.mark.parametrize(("ratio", "weight", "expected"), [(1.8, 1, -1.2), (0.2, -1, 0.8)])
def test_clips_favorable_updates(ratio: float, weight: float, expected: float) -> None:
    logits = torch.tensor([[[ratio, 2 - ratio]]]).log().requires_grad_()
    old = torch.zeros_like(logits)

    loss = clipped_rerank_loss(
        logits, torch.tensor([[0]]), torch.tensor([[float(weight)]]), rollout=old, reference=old, penalty=0
    )
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert not logits.grad.any()


@pytest.mark.parametrize("actions", [[[1, 1]], [[-1, 0]], [[0, 2]], [[0.0, 1.0]]])
def test_rejects_invalid_trajectories(actions: list[list[float]]) -> None:
    x = torch.zeros(1, 2, 2)
    with pytest.raises(ValueError, match="positions|twice"):
        clipped_rerank_loss(x, torch.tensor(actions), x[:, 0], rollout=x, reference=x)


def test_rejects_invalid_rewards_and_parameters() -> None:
    x = torch.ones(2, 1)
    with pytest.raises(ValueError, match="finite"):
        prefix_advantages(x, x * torch.nan)
    with pytest.raises(ValueError, match="discount"):
        prefix_advantages(x, x, discount=1.1)

    panel = x.unsqueeze(-1)
    with pytest.raises(ValueError, match="clipping"):
        clipped_rerank_loss(panel, x.long() - 1, x, rollout=panel, reference=panel, clip=0)
