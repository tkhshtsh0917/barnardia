"""Regression tests for checkpoint averaging."""

import pytest
import torch

from barnardia.train.averaging import average_weights


def test_average_preserves_dtype_and_owns_storage() -> None:
    weight = torch.tensor([60000.0, 1.0], dtype=torch.float16, requires_grad=True)
    first = {"w": weight, "b": torch.tensor(1.0)}
    second = {"b": torch.tensor(3.0), "w": torch.tensor([60000.0, 3.0], dtype=weight.dtype)}

    merged = average_weights([first, second])
    assert not merged["w"].requires_grad
    torch.testing.assert_close(merged["w"], torch.tensor([60000.0, 2.0], dtype=weight.dtype))
    assert merged["b"] == 2
    average_weights([first])["w"].zero_()
    assert weight[1] == 1


@pytest.mark.parametrize("states", [[], [{}], [{"a": torch.ones(1)}, {"b": torch.ones(1)}]])
def test_invalid_keys(states: list) -> None:
    with pytest.raises(ValueError, match="nonempty|names"):
        average_weights(states)


@pytest.mark.parametrize(
    "other",
    [
        torch.ones(2),
        torch.ones(1).double(),
        torch.tensor([1]),
        torch.tensor([float("nan")]),
        torch.ones(1, device="meta"),
    ],
)
def test_incompatible_parameter(other: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="parameter: w"):
        average_weights([{"w": torch.ones(1)}, {"w": other}])
