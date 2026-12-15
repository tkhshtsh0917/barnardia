"""Check fallback decisions against grouped, paired gains."""

import pytest
import torch

from barnardia.rerank.calibration import CalibratedPolicy, domain_choice


@pytest.mark.parametrize(("delta", "expected"), [(0.0, "base"), (-0.5, "base"), (0.5, "other")])
def test_constant_differences(delta, expected):
    scores = torch.zeros(4, 50)
    values = {"other": torch.full((4,), delta), "base": torch.zeros(4)}
    policy = CalibratedPolicy.fit(scores, values, torch.tensor([1, 1, 2, 2]), fallback="base")
    assert domain_choice(values, fallback="base") == expected
    assert policy.choose(scores[0]) == expected


def test_uncertain_group_advantage_returns_to_baseline():
    scores = torch.zeros(6, 100)
    values = {"base": torch.zeros(6), "other": torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, -0.5])}
    groups = torch.tensor([1, 1, 1, 1, 1, 2])
    policy = CalibratedPolicy.fit(scores, values, groups, fallback="base")

    assert domain_choice(values, fallback="base") == "other"
    assert policy.choose(scores[0]) == "base"
    with pytest.raises(ValueError, match="width"):
        policy.choose(scores[0, :50])


def test_invalid_inputs():
    scores = torch.ones(2, 50)
    values = {"a": torch.zeros(2), "b": torch.ones(2)}
    with pytest.raises(ValueError, match="distinct"):
        CalibratedPolicy.fit(scores, values, torch.zeros(2, dtype=torch.long), fallback="a")
    with pytest.raises(ValueError, match="aligned"):
        CalibratedPolicy.fit(scores, values, torch.arange(3), fallback="a")
    with pytest.raises(ValueError, match="finite"):
        domain_choice({**values, "b": torch.tensor([0.0, torch.nan])}, fallback="a")
