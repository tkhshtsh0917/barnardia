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


@pytest.fixture
def tied_head() -> EvidenceSetValue:
    # Identical inputs to a random MLP can differ by a rounding unit across batch lanes.
    model = EvidenceSetValue(2).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.contribution.bias.fill_(0.5)

    return model


@pytest.mark.parametrize("count", [3, 4, 6, 16])
def test_stable_tie_breaking(tied_head: EvidenceSetValue, count: int) -> None:
    assert select_evidence_pair(tied_head, torch.ones(count, 2)) == (0, 1)


@pytest.mark.parametrize("count", [1, 17])
def test_invalid_panel_size(count: int) -> None:
    with pytest.raises(ValueError, match="panel"):
        select_evidence_pair(EvidenceSetValue(3), torch.zeros(count, 3))


def test_residual_pair_uses_both_document_priors(tied_head: EvidenceSetValue) -> None:
    features = torch.ones(4, 2)
    prior = torch.tensor([1.0, 5.0, 0.0, 4.0])

    assert select_evidence_pair(tied_head, features, prior_scores=prior) == (1, 3)
    assert select_evidence_pair(tied_head, features) == (0, 1)


@pytest.mark.parametrize("prior", [torch.ones(3), torch.ones(2).long(), torch.tensor([0.0, float("nan")])])
def test_rejects_invalid_document_priors(prior: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="prior|utility"):
        select_evidence_pair(EvidenceSetValue(2), torch.ones(2, 2), prior_scores=prior)


@pytest.mark.parametrize(("limit", "expected"), [(None, (1, 2)), (0, (0, 1)), (1, (0, 2)), (2, (1, 2))])
def test_prior_limit_filters_pairs_before_ranking(limit, expected):
    model = EvidenceSetValue(1, hidden=1)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.encode[0].weight.fill_(1)
        model.contribution.weight.fill_(10)

    values = torch.tensor([[0.0], [1.0], [2.0]])
    prior = torch.tensor([3.0, 2.0, 1.0])
    assert select_evidence_pair(model, values, prior_scores=prior, max_prior_drop=limit) == expected


@pytest.mark.parametrize("limit", [-1, True, float("inf"), float("nan")])
def test_rejects_invalid_limits(limit):
    with pytest.raises(ValueError, match="drop limit"):
        select_evidence_pair(
            EvidenceSetValue(1), torch.ones(2, 1), prior_scores=torch.ones(2), max_prior_drop=limit
        )


def test_limit_requires_baseline_logits():
    with pytest.raises(ValueError, match="requires prior"):
        select_evidence_pair(EvidenceSetValue(1), torch.ones(2, 1), max_prior_drop=1.0)
