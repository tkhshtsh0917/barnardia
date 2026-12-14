"""Presentation order is separate from membership and relevance rank."""

import pytest
import torch

from barnardia.rerank.utility import order_evidence_pair


def test_assignment_uses_both_questions_and_leaves_input_intact() -> None:
    scores = torch.tensor([[0.9, 0.8], [1.0, 0.1]])
    before = scores.clone()

    assert order_evidence_pair(scores) == (1, 0)
    assert order_evidence_pair(scores.flip(0)) == (0, 1)
    torch.testing.assert_close(scores, before)


def test_equal_totals_preserve_input_order() -> None:
    assert order_evidence_pair(torch.tensor([[-1.0, -2.0], [2.0, 1.0]])) == (0, 1)


@pytest.mark.parametrize("matrix", [torch.ones(2, 1), torch.eye(2).long(), torch.eye(2) * torch.nan])
def test_invalid_affinity(matrix: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="affinity"):
        order_evidence_pair(matrix)


def test_large_affinities_do_not_create_a_false_tie() -> None:
    matrix = torch.tensor([[1e308, 1.1e308], [1e308, 1e308]], dtype=torch.float64)
    assert order_evidence_pair(matrix) == (1, 0)
