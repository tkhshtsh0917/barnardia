"""Exercise mining with incomplete labels and multiple valid answers."""

import pytest
import torch

from barnardia.train.mining import outranking_candidates


def test_use_best_positive_and_ignore_ties_and_unanchored_rows() -> None:
    scores = torch.tensor([[2.0, 3, 4, 5, 4], [1, 2, 3, 4, 5]])
    positive = torch.tensor([[1, 0, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)

    flagged = outranking_candidates(scores, positive)

    assert flagged.nonzero().tolist() == [[0, 3]]


def test_mask_limits_review_without_removing_anchors() -> None:
    scores = torch.tensor([[-1.0, 0, 1, 2]])
    positive = torch.tensor([[False, True, False, False]])
    eligible = torch.tensor([[True, False, False, True]])

    assert outranking_candidates(scores, positive, eligible=eligible).nonzero().tolist() == [[0, 3]]


@pytest.mark.parametrize(
    "scores", [torch.empty(0, 1), torch.ones(2), torch.tensor([[1]]), torch.tensor([[float("nan")]])]
)
def test_invalid_scores(scores: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="scores|matrix"):
        outranking_candidates(scores, scores.bool())


@pytest.mark.parametrize(
    "mask",
    [
        torch.ones(1, 2),
        torch.zeros(1, 1, dtype=torch.bool),
        torch.ones(1, 2, device="meta", dtype=torch.bool),
    ],
)
def test_invalid_mask(mask: torch.Tensor) -> None:
    scores = torch.ones(1, 2)
    with pytest.raises(ValueError, match="boolean masks"):
        outranking_candidates(scores, scores.bool(), eligible=mask)
