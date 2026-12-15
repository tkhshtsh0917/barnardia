"""Keep the reserve out of teacher comparisons and preserve query alignment."""

import pytest
import torch

from barnardia.train.distillation import replace_suspect_negatives


def test_reserve_is_never_compared_and_ties_are_stable() -> None:
    teacher = torch.tensor([[2.0, 2, 2, 5], [3, 1, 2, -1]])
    original = teacher.clone()

    selected = replace_suspect_negatives(teacher)
    limited = replace_suspect_negatives(teacher, only_reversals=True)

    assert selected.tolist() == [[0, 3, 2], [0, 1, 3]]
    assert limited.tolist() == [[0, 3, 2], [0, 1, 2]]
    torch.testing.assert_close(teacher, original)


@pytest.mark.parametrize(
    "scores",
    [
        torch.zeros(3),
        torch.empty(0, 3),
        torch.ones(1, 2),
        torch.tensor([[1, 2, 3]]),
        torch.tensor([[1.0, 2, float("nan")]]),
    ],
)
def test_invalid_panels(scores: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="expected"):
        replace_suspect_negatives(scores)
