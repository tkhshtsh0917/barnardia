"""Check the sign, pairing and intercept of learned omission effects."""

import pytest
import torch

from barnardia.train.removal import fit_removal_model


def test_omission_is_relative_to_each_full_panel() -> None:
    features = torch.tensor([[[-1.0], [1.0]], [[-1.0], [1.0]]])
    rewards = torch.tensor([[1, 3], [8, 10]])
    model = fit_removal_model(features, torch.tensor([2, 9]), rewards, ridge=1)

    predicted = model(features.double()).squeeze(-1)
    torch.testing.assert_close(predicted, features.double().squeeze(-1) * 0.8)


def test_constant_features_preserve_average_gain() -> None:
    features = torch.ones(1, 2, 2)
    model = fit_removal_model(features, torch.zeros(1), torch.tensor([[0.0, 0.5]]), ridge=2)

    assert model(features.double())[0, 0].item() == pytest.approx(0.25)


def test_invalid_pairing_and_nonfinite_inputs() -> None:
    x = torch.zeros(2, 3, 4)
    y = torch.zeros(2)
    z = torch.zeros(2, 3)

    with pytest.raises(ValueError, match="aligned"):
        fit_removal_model(x, y[:, None], z, ridge=1)
    with pytest.raises(ValueError, match="finite"):
        fit_removal_model(x, y, z + torch.inf, ridge=1)
    with pytest.raises(ValueError, match="ridge"):
        fit_removal_model(x, y, z, ridge=0)
