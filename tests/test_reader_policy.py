"""Test action selection on variable-size, fully evaluated reader panels."""

import pytest
import torch

from barnardia.train.reader_policy import fit_reader_policy


def test_reader_policy_is_invariant_to_action_order_and_ignores_singletons():
    x = torch.eye(3, requires_grad=True)
    y = torch.tensor([0.2, 1.0, -0.2], requires_grad=True)
    panels = [(x[:2], y[:2]), (x, y), (x[2:], y[2:])]
    model = fit_reader_policy(panels, penalty=0.05, steps=12)
    other = fit_reader_policy([(x[:2], y[:2]), (x.flip(0), y.flip(0))], penalty=0.05, steps=12)

    assert model(x).argmax().item() == 1
    torch.testing.assert_close(model.weight, other.weight)
    assert x.grad is None
    assert y.grad is None


def test_equal_rewards_keep_a_uniform_policy():
    model = fit_reader_policy([(torch.eye(2), torch.ones(2))], penalty=0.1, steps=2)
    assert torch.equal(model.weight, torch.zeros_like(model.weight))


@pytest.mark.parametrize(
    ("panels", "reason"),
    [
        ([], "alternative"),
        ([(torch.ones(1, 2), torch.ones(1))], "alternative"),
        ([(torch.eye(2), torch.ones(1))], "one reward"),
        ([(torch.eye(2), torch.ones(2)), (torch.eye(3), torch.ones(3))], "width"),
        ([(torch.eye(2), torch.tensor([1, float("nan")]))], "finite"),
    ],
)
def test_bad_panels(panels, reason):
    with pytest.raises(ValueError, match=reason):
        fit_reader_policy(panels, penalty=0.1)


@pytest.mark.parametrize("setting", [{"steps": 0}, {"learning_rate": 0}, {"penalty": -1}])
def test_bad_settings(setting):
    with pytest.raises(ValueError, match="positive|penalty"):
        fit_reader_policy([(torch.eye(2), torch.ones(2))], **{"penalty": 0.1, **setting})
