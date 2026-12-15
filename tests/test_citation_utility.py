"""Verify order effects and the explicit cost of an incorrect citation."""

import pytest
import torch

from barnardia.train.utility_targets import citation_adjusted_utility, position_weighted_utility


def test_position_and_citation_are_separate_effects():
    probabilities = torch.ones(3, 2)
    labels = torch.tensor([[True, False], [False, True], [True, False]])
    weights = torch.tensor([3.0, 1.0])
    errors = torch.tensor([False, False, True])

    result = citation_adjusted_utility(probabilities, labels, weights, errors, penalty=0.25)
    assert result[0] > result[1]
    assert result[0] - result[2] == pytest.approx(0.25)
    torch.testing.assert_close(
        citation_adjusted_utility(probabilities, labels, weights, errors, penalty=0),
        position_weighted_utility(probabilities, labels, weights),
    )


@pytest.mark.parametrize("penalty", [-1.0, float("nan"), True])
def test_invalid_penalty(penalty):
    p = torch.ones(1, 2)
    with pytest.raises(ValueError, match="penalty"):
        citation_adjusted_utility(p, p.bool(), p[0], torch.tensor([True]), penalty=penalty)


def test_rejects_broadcast_errors():
    p = torch.ones(2, 2)
    with pytest.raises(ValueError, match="boolean"):
        citation_adjusted_utility(p, p.bool(), p[0], torch.tensor([True]), penalty=0.25)
