"""Check the training signal against hand-calculated rank swaps."""

import math

import pytest
import torch

from barnardia.train.encoders.cross.fit import objective_loss
from barnardia.train.ranking import swap_loss


def test_single_swap_matches_change_in_ndcg() -> None:
    scores = torch.tensor([[1.0, 0.0]], requires_grad=True)
    gains = torch.tensor([[0, 1]])

    loss = objective_loss(scores, gains, "lambdarank")
    expected = math.log1p(math.e) * (1 - 1 / math.log2(3))
    assert loss.item() == pytest.approx(expected)

    loss.backward()
    assert scores.grad[0, 0] > 0 > scores.grad[0, 1]


def test_membership_only_ignores_order_within_the_cutoff() -> None:
    scores = torch.tensor([[3.0, 2.0, 1.0]])
    gains = torch.tensor([[0, 1, 0]])

    loss = swap_loss(scores, gains, 2, membership_only=True)
    assert loss.item() == pytest.approx(math.log1p(math.exp(-1)))


def test_ties_and_empty_relevance_produce_zero_gradient() -> None:
    scores = torch.tensor([[1000.0, -1000.0], [0.0, 0.0]], requires_grad=True)
    gains = torch.tensor([[1, 1], [0, 0]])

    loss = swap_loss(scores, gains, cutoff=1).sum()
    loss.backward()
    assert loss.item() == 0
    assert not scores.grad.any()


def test_teacher_can_supply_signal_for_equal_gains() -> None:
    scores = torch.zeros(1, 3, requires_grad=True)
    teacher = torch.tensor([[0.1, 0.2, 0.7]])

    loss = objective_loss(scores, torch.ones_like(scores), "lambdarank", teacher)
    loss.backward()
    assert scores.grad.argmin().item() == 2


@pytest.mark.parametrize("cutoff", [0, -1, True, 1.5])
def test_invalid_cutoff(cutoff: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        swap_loss(torch.ones(1, 2), torch.ones(1, 2), cutoff)


@pytest.mark.parametrize(("labels", "direction"), [([0, 0, 1], 1), ([1, 1, 0], -1)])
def test_top1_only_compares_the_leader_with_opposite_gains(labels: list[int], direction: int) -> None:
    scores = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)

    loss = objective_loss(scores, torch.tensor([labels]), "top1")
    loss.backward()

    assert loss.item() == pytest.approx(math.log1p(math.exp(2 * direction)))
    assert scores.grad[0, 1] == 0
    assert scores.grad[0, 0] * direction > 0
    assert scores.grad[0, 2] == -scores.grad[0, 0]
