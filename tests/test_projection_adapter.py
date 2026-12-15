"""Check that folding a trained adapter preserves inference and source weights."""

import pytest
import torch
from torch import nn

from barnardia.train.encoders.cross.adapter import LowRankProjection


@pytest.mark.parametrize("bias", [True, False])
def test_train_and_merge_projection(bias: bool) -> None:
    layer = nn.Linear(4, 6, bias=bias, dtype=torch.float64)
    inputs = torch.arange(12, dtype=torch.float64).view(3, 4)
    expected = layer(inputs).detach()
    adapter = LowRankProjection(layer, rank=2, alpha=3.0)
    torch.testing.assert_close(adapter(inputs), expected)

    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.01)
    adapter(inputs).square().mean().backward()
    optimizer.step()
    assert not torch.equal(adapter(inputs), expected)
    assert all(p.grad is None for p in adapter.base.parameters())

    merged = adapter.merged()
    torch.testing.assert_close(merged(inputs), adapter(inputs))
    merged.weight.zero_()
    torch.testing.assert_close(adapter.merged()(inputs), adapter(inputs))
    torch.testing.assert_close(layer(inputs), expected)
    assert layer.weight.requires_grad


@pytest.mark.parametrize("rank", [True, 0, 3])
def test_invalid_rank(rank: int) -> None:
    with pytest.raises(ValueError, match="rank"):
        LowRankProjection(nn.Linear(2, 4), rank=rank, alpha=1)


@pytest.mark.parametrize("alpha", [-1, float("nan"), float("inf")])
def test_invalid_scale(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        LowRankProjection(nn.Linear(2, 4), rank=1, alpha=alpha)


def test_reject_nonfinite_export() -> None:
    adapter = LowRankProjection(nn.Linear(2, 4), rank=1, alpha=1)
    with torch.no_grad():
        adapter.up.weight.fill_(float("inf"))

    with pytest.raises(ValueError, match="nonfinite"):
        adapter.merged()
