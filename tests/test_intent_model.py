"""Question and passage ordering should not encode relevance."""

import pytest
import torch
from torch.nn import functional as F

from barnardia.train.intent_support import IntentSupport


def test_shared_mapping_preserves_both_axes() -> None:
    model = IntentSupport(2)
    x = torch.arange(24, dtype=torch.float32).reshape(2, 2, 3, 2) / 10

    output = model(x)

    assert output.shape == (2, 2, 3)
    torch.testing.assert_close(model(x.flip(1, 2)), output.flip(1, 2))
    torch.testing.assert_close(model(x[:, :1]), output[:, :1])


def test_missing_and_shared_evidence_produce_independent_gradients() -> None:
    model = IntentSupport(1)
    logits = model(torch.ones(1, 3, 1, 1))
    target = torch.tensor([[[1.0], [1.0], [0.0]]])

    loss = F.binary_cross_entropy_with_logits(logits, target)
    (gradient,) = torch.autograd.grad(loss, logits)

    assert gradient[0, 0] < 0
    assert gradient[0, 1] < 0
    assert gradient[0, 2] > 0


@pytest.mark.parametrize(
    "value", [torch.ones(1, 2, 3), torch.empty(1, 2, 0, 1), torch.full((1, 1, 1, 1), torch.nan)]
)
def test_malformed_features(value: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="features"):
        IntentSupport(1)(value)


def test_invalid_model_width() -> None:
    with pytest.raises(ValueError, match="width"):
        IntentSupport(0)
