"""Check expected utility and gradients for a two-stage reader policy."""

import pytest

torch = pytest.importorskip("torch")

from barnardia.train.joint_utility import joint_reader_loss  # noqa: E402


def example():
    return {
        "presentation": torch.zeros(1, 2, requires_grad=True),
        "decisions": torch.zeros(1, 2, 1, 2, requires_grad=True),
        "evidence_reward": torch.tensor([[0.5, 0.0]], requires_grad=True),
        "answer_rewards": torch.tensor([[[[0.0, 1.0]], [[0.0, -2.0]]]], requires_grad=True),
        "presentation_reference": torch.zeros(1, 2, requires_grad=True),
        "decision_reference": torch.zeros(1, 2, 1, 2, requires_grad=True),
        "penalty": 0.25,
    }


def test_decisions_and_presentation_both_learn():
    data = example()
    loss = joint_reader_loss(**data)
    # Two equally likely panels have utilities of +1 and -1.
    assert loss.item() == pytest.approx(0)
    loss.backward()

    assert data["presentation"].grad.tolist() == [[-0.5, 0.5]]
    assert data["decisions"].grad.tolist() == [[[[0.125, -0.125]], [[-0.25, 0.25]]]]
    for key in ("evidence_reward", "answer_rewards", "presentation_reference", "decision_reference"):
        assert data[key].grad is None


@pytest.mark.parametrize("key", ["presentation_reference", "decision_reference"])
def test_divergence_penalizes_changes_to_either_policy(key):
    data = example()
    data[key] = data[key].detach()
    data[key][..., 1] = 2

    assert joint_reader_loss(**data).item() > 0


def test_repeated_questions_do_not_increase_answer_weight():
    data = example()
    data["presentation"] = torch.tensor([[2.0, 0.0]])
    expected = joint_reader_loss(**data)

    for key in ("decisions", "decision_reference", "answer_rewards"):
        data[key] = data[key].repeat(1, 1, 3, 1)

    torch.testing.assert_close(joint_reader_loss(**data), expected)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("presentation", torch.zeros(1, 1), "axes"),
        ("decisions", torch.zeros(1, 2, 0, 2), "nonempty"),
        ("answer_rewards", torch.zeros(1, 2), "shapes"),
        ("decision_reference", torch.ones(1, 2, 1, 2).long(), "logits"),
        ("evidence_reward", torch.tensor([[0.0, float("nan")]]), "rewards"),
        ("penalty", -0.1, "penalty"),
    ],
)
def test_invalid_observations(key, value, message):
    data = example()
    data[key] = value

    with pytest.raises(ValueError, match=message):
        joint_reader_loss(**data)
