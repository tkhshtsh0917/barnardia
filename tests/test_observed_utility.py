"""Incomplete reader feedback must not become implicit negative labels."""

import pytest
import torch

from barnardia.train.utility import observed_utility_loss


def test_unmeasured_pairs_are_excluded_from_both_policies() -> None:
    logits = torch.tensor([[0.0, 99, 0], [0, 0, 0], [0, 0, 99]], requires_grad=True)
    reference = torch.zeros_like(logits, requires_grad=True)
    rewards = torch.tensor([[1.0, torch.nan, 0], [1, 1, 1], [0, 0, -100]], requires_grad=True)
    observed = torch.tensor([[True, False, True], [True] * 3, [True, True, False]])

    loss = observed_utility_loss(logits, rewards, observed, reference=reference, penalty=0.5)
    loss.backward()

    assert loss.item() == pytest.approx(-0.5)
    assert reference.grad is None
    assert rewards.grad is None
    torch.testing.assert_close(logits.grad[0], torch.tensor([-1 / 12, 0, 1 / 12]))
    assert not logits.grad[~observed].any()


@pytest.mark.parametrize(
    "mask", [torch.eye(2), torch.eye(2, dtype=torch.bool), torch.ones(2, 1, dtype=torch.bool)]
)
def test_incomplete_or_invalid_observation_mask(mask: torch.Tensor) -> None:
    x = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="measured actions|observation mask"):
        observed_utility_loss(x, x, mask, reference=x, penalty=0.0)


def test_observed_rewards_must_be_finite() -> None:
    x = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="finite"):
        observed_utility_loss(x, x + torch.nan, x == 0, reference=x, penalty=0.1)
