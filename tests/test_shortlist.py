"""Check shortlist boundaries and gradient direction."""

import pytest
import torch
from torch.nn.functional import softplus

from barnardia.train.shortlist import shortlist_loss


def test_each_query_contributes_equally_at_its_own_boundary():
    scores = torch.tensor([[5.0, 4.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    labels = torch.tensor([[False, True, False, False], [True, False, True, True]])

    loss = shortlist_loss(scores, labels, 2)
    loss.backward()

    expected = softplus(torch.tensor([-2.0, -1.0]))
    torch.testing.assert_close(loss, (expected[0] + expected.mean()) / 2)
    assert scores.grad.sign().tolist() == [[0, -1, 1, 0], [0, 1, -1, -1]]


def test_ties_follow_input_order_and_low_precision_gradients_are_finite():
    scores = torch.zeros(1, 4, dtype=torch.float16, requires_grad=True)

    shortlist_loss(scores, torch.tensor([[True, False, False, True]]), 1).backward()

    assert scores.grad.tolist() == [[-0.5, 0.5, 0.0, 0.0]]


@pytest.mark.parametrize("k", [0, 3, True, 1.5])
def test_invalid_cutoff(k):
    with pytest.raises(ValueError, match="cutoff"):
        shortlist_loss(torch.ones(1, 3), torch.tensor([[True, False, True]]), k)


@pytest.mark.parametrize("value", [True, False])
def test_missing_class(value):
    with pytest.raises(ValueError, match="both"):
        shortlist_loss(torch.ones(1, 3), torch.full((1, 3), value), 1)


def test_invalid_scores_and_labels():
    scores = torch.tensor([[1.0, float("nan")]])
    with pytest.raises(ValueError, match="finite"):
        shortlist_loss(scores, torch.tensor([[False, True]]), 1)

    with pytest.raises(ValueError, match="boolean"):
        shortlist_loss(torch.ones(1, 2), torch.ones(1, 2), 1)


def test_large_finite_penalties_have_a_representable_mean():
    scores = torch.tensor([[-2e38, -2e38, 1e38]] * 2, requires_grad=True)
    labels = torch.tensor([[True, True, False]] * 2)

    loss = shortlist_loss(scores, labels, 2)
    loss.backward()

    assert loss.item() == pytest.approx(3e38)
    assert scores.grad.isfinite().all()
