"""Test relative supervision on small judged panels."""

import pytest
import torch

from barnardia.train.pairwise import margin_mse, pairwise_hinge


def test_equal_query_weights_and_ignored_ties() -> None:
    scores = torch.tensor([[2.0, 0, 0], [0.0, 1, 2]], requires_grad=True)
    gains = torch.tensor([[1, 0, 0], [2, 1, 0]])
    loss = pairwise_hinge(scores, gains)
    assert loss.item() == pytest.approx(7 / 6)
    loss.backward()
    torch.testing.assert_close(scores.grad[0], torch.zeros(3))


def test_teacher_is_detached_and_preserves_reversed_order() -> None:
    scores = torch.tensor([[2.0, 0, 1]], requires_grad=True)
    gains = torch.tensor([[1, 0, 0]])
    teacher = torch.tensor([[0.0, 1, 0]], requires_grad=True)
    loss = margin_mse(scores, gains, teacher)
    assert loss.item() == 5
    torch.testing.assert_close(margin_mse(scores + 7, gains, teacher - 5), loss)
    loss.backward()
    assert teacher.grad is None
    assert scores.grad[0, 0] > 0


def test_invalid_pairs() -> None:
    scores = torch.ones(1, 2)
    gains = torch.tensor([[1, 0]])
    with pytest.raises(ValueError, match="preference"):
        pairwise_hinge(scores, scores)
    with pytest.raises(ValueError, match="nonnegative"):
        pairwise_hinge(scores, -gains)
    with pytest.raises(ValueError, match="margin"):
        pairwise_hinge(scores, gains, margin=float("nan"))
    with pytest.raises(ValueError, match="teacher"):
        margin_mse(scores, gains, scores[:, :1])
    with pytest.raises(ValueError, match="matrices"):
        pairwise_hinge(scores, gains.T)
