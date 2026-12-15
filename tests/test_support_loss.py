"""Independent supervision for partial, missing and alternative evidence."""

import pytest
import torch

from barnardia.train.objectives import support_loss


def test_multiple_answers_and_missing_intents() -> None:
    logits = torch.zeros(1, 3, 3, requires_grad=True)
    targets = torch.tensor([[[1.0, 1.0, 0.5], [0.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]])

    loss = support_loss(logits, targets)
    loss.backward()

    assert loss.item() == pytest.approx(0.693147, abs=1e-6)
    expected = torch.tensor([[[-1 / 12, -1 / 12, 0], [0.25, 0, 0], [0, 0, 0]]])
    torch.testing.assert_close(logits.grad, expected)


@pytest.mark.parametrize("invalid", [float("nan"), -0.5, 1.1, -1.0])
def test_rejects_unusable_targets(invalid: float) -> None:
    logits = torch.ones(1, 1, 1)
    with pytest.raises(ValueError, match="judged"):
        support_loss(logits, torch.full_like(logits, invalid))


def test_rejects_invalid_scores() -> None:
    x = torch.ones(1, 1, 1)
    with pytest.raises(ValueError, match="rank three"):
        support_loss(x, x[0])
    with pytest.raises(ValueError, match="finite"):
        support_loss(x * torch.inf, x)


def test_half_precision_support_uses_wider_accumulation():
    logits = torch.full((1, 1, 1000), 70.0, dtype=torch.float16, requires_grad=True)

    loss = support_loss(logits, torch.zeros_like(logits))
    loss.backward()

    assert loss.item() == pytest.approx(70.0)
    assert (logits.grad > 0).all()
