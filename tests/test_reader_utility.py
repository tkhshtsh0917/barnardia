"""Verify reader reward direction and isolation from fixed targets."""

import pytest
import torch

from barnardia.train.utility import reader_utility_loss


def test_exact_expectation_and_gradient_direction() -> None:
    logits = torch.zeros((1, 2), requires_grad=True)
    reference = torch.zeros_like(logits, requires_grad=True)
    rewards = torch.tensor([[1.0, -0.5]], requires_grad=True)

    loss = reader_utility_loss(logits, rewards, reference=reference, penalty=0.25)
    assert loss.item() == pytest.approx(-0.25)
    loss.backward()

    assert reference.grad is None
    assert rewards.grad is None
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.375, 0.375]]))


def test_kl_pulls_policy_back_when_reader_is_indifferent() -> None:
    logits = torch.tensor([[1.0, 0.0]], requires_grad=True)
    zero = torch.zeros_like(logits)
    loss = reader_utility_loss(logits, zero, reference=zero, penalty=0.5)
    loss.backward()

    assert loss > 0
    assert logits.grad[0, 0] > 0


def test_invalid_action_matrices() -> None:
    x = torch.ones(2, 2)
    with pytest.raises(ValueError, match="matching"):
        reader_utility_loss(x, x[:, :1], reference=x, penalty=1)
    with pytest.raises(ValueError, match="penalty"):
        reader_utility_loss(x, x, reference=x, penalty=-1)
    with pytest.raises(ValueError, match="finite"):
        reader_utility_loss(x, x * torch.nan, reference=x, penalty=0)
