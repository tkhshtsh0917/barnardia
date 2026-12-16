"""Candidate context must respect permutation, padding and query boundaries."""

import pytest
import torch

from barnardia.train.candidate_attention import CandidateAttention


def test_attention_after_an_update_is_permutation_equivariant() -> None:
    torch.manual_seed(42)
    model = CandidateAttention(8)
    pairs, scores = torch.randn(2, 5, 8), torch.randn(2, 5)
    torch.testing.assert_close(model(pairs, scores), scores, rtol=0, atol=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(3):
        optimizer.zero_grad()
        model(pairs, scores).square().mean().backward()
        optimizer.step()

    expected = model(pairs, scores)
    assert not torch.allclose(expected, scores)
    order = [2, 4, 1, 3, 0]
    torch.testing.assert_close(model(pairs[:, order], scores[:, order]), expected[:, order])
    torch.testing.assert_close(model(pairs[:1], scores[:1]), expected[:1])


def test_masked_candidates_cannot_change_valid_scores() -> None:
    model = CandidateAttention(4)
    torch.nn.init.ones_(model.residual[-1].weight)
    pairs, scores = torch.randn(1, 4, 4), torch.randn(1, 4)
    pairs[:, 2:] = torch.nan

    mask = torch.tensor([[True, True, False, False]])
    result = model(pairs, scores, mask)
    torch.testing.assert_close(result[:, :2], model(pairs[:, :2], scores[:, :2]))
    torch.testing.assert_close(result[:, 2:], scores[:, 2:])


@pytest.mark.parametrize("mask", [torch.zeros(1, 2, dtype=torch.bool), torch.ones(1, 2)])
def test_reject_invalid_mask(mask: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="boolean mask"):
        CandidateAttention(4)(torch.ones(1, 2, 4), torch.ones(1, 2), mask)
