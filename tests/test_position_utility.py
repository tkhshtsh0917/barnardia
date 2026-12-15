"""Check the relationship between ordered and unordered training targets."""

import pytest
import torch

from barnardia.train.utility_targets import fixed_set_udcg, position_weighted_utility


def test_uniform_weights_recover_the_full_set_and_detach() -> None:
    p = torch.tensor([[0.3, 0.9], [1.0, 0.0]], requires_grad=True)
    labels = torch.tensor([[True, False], [False, True]])
    membership = torch.ones(1, 2, dtype=torch.bool)

    target = position_weighted_utility(p, labels, torch.ones(2))
    assert not target.requires_grad
    torch.testing.assert_close(target, fixed_set_udcg(p, labels, membership)[:, 0])


def test_order_matters_only_through_relative_weights() -> None:
    p = torch.ones(1, 2)
    labels = torch.tensor([[True, False]])
    weights = torch.tensor([2.0, 1.0])

    first = position_weighted_utility(p, labels, weights)
    last = position_weighted_utility(p, labels.flip(1), weights)
    assert first > last
    torch.testing.assert_close(first, position_weighted_utility(p, labels, weights * 100))


@pytest.mark.parametrize("weights", [[0.0, 0.0], [-1.0, 1.0], [float("nan"), 0.0], [1.0], [1, 2]])
def test_invalid_position_prior(weights: list[float]) -> None:
    with pytest.raises(ValueError, match="weights"):
        position_weighted_utility(torch.ones(1, 2), torch.ones(1, 2, dtype=torch.bool), torch.tensor(weights))
