"""Check exact contributions against explicit permutations and small games."""

from itertools import permutations

import pytest
import torch

from barnardia.train.coalitions import exact_shapley


def test_redundancy_complementarity_and_distraction() -> None:
    rewards = torch.tensor([[0.0, 1, 1, 1], [0.0, 0, 0, 1], [0.5, 1, 0, 0.5]], requires_grad=True)
    values = exact_shapley(rewards)

    torch.testing.assert_close(values, torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.5, -0.5]]))
    assert not values.requires_grad


def test_attribution_matches_permutation_average() -> None:
    rewards = torch.arange(16, dtype=torch.float64).sin()
    total = torch.zeros(4, dtype=rewards.dtype)
    for order in permutations(range(4)):
        mask = 0
        for i in order:
            new_mask = mask | (1 << i)
            total[i] += rewards[new_mask] - rewards[mask]
            mask = new_mask

    values = exact_shapley(rewards)
    torch.testing.assert_close(values, total / 24)
    torch.testing.assert_close(values.sum(), rewards[-1] - rewards[0])


@pytest.mark.parametrize("bad", [torch.ones(1), torch.zeros(3), torch.ones(0, 2), torch.tensor([0, 1])])
def test_invalid_panels(bad: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="expected"):
        exact_shapley(bad)


def test_missing_outcomes_cannot_be_replaced_with_zero() -> None:
    with pytest.raises(ValueError, match="nonfinite"):
        exact_shapley(torch.tensor([0.0, float("nan")]))
