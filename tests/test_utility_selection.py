"""Test pair selection at the boundary between head and reranker."""

from itertools import combinations

import pytest
import torch

from barnardia.rerank.utility import select_evidence_pair
from barnardia.train.set_utility import EvidenceSetValue


@pytest.mark.parametrize("count", [2, 6, 16])
def test_pair_selection_matches_individual_set_scores(count: int) -> None:
    torch.manual_seed(53)
    model = EvidenceSetValue(4).eval()
    features = torch.randn(count, 4)

    def value(pair: tuple[int, int]) -> float:
        members = features[list(pair)].unsqueeze(0)
        scores, _ = model(members, torch.ones(1, 2, dtype=torch.bool))
        return scores.item()

    expected = max(combinations(range(count), 2), key=value)
    assert select_evidence_pair(model, features) == expected


def test_stable_tie_breaking() -> None:
    assert select_evidence_pair(EvidenceSetValue(2), torch.ones(6, 2)) == (0, 1)


@pytest.mark.parametrize("count", [1, 17])
def test_invalid_panel_size(count: int) -> None:
    with pytest.raises(ValueError, match="panel"):
        select_evidence_pair(EvidenceSetValue(3), torch.zeros(count, 3))


def test_residual_pair_uses_both_document_priors() -> None:
    model = EvidenceSetValue(2)
    features = torch.ones(4, 2)
    prior = torch.tensor([1.0, 5.0, 0.0, 4.0])

    assert select_evidence_pair(model, features, prior_scores=prior) == (1, 3)
    assert select_evidence_pair(model, features) == (0, 1)


@pytest.mark.parametrize("prior", [torch.ones(3), torch.ones(2).long(), torch.tensor([0.0, float("nan")])])
def test_rejects_invalid_document_priors(prior: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="prior|utility"):
        select_evidence_pair(EvidenceSetValue(2), torch.ones(2, 2), prior_scores=prior)
