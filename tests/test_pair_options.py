"""Exercise baseline retention, interpolation and tie handling."""

import pytest
import torch

from barnardia.rerank.utility import evidence_pair_options, select_evidence_pair
from barnardia.train.set_utility import EvidenceSetValue


def test_keep_the_baseline_even_if_the_correction_replaces_both_passages():
    model = EvidenceSetValue(1, hidden=1)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.encode[0].weight.fill_(1)
        model.contribution.weight.fill_(10)

    x = torch.tensor([[0.0], [0.0], [3.0], [2.0]])
    prior = torch.tensor([10.0, 9.0, 0.0, 0.0])
    options = evidence_pair_options(model, x, prior_scores=prior, strengths=(0.1, 0.4, 1.0))

    assert options == ((0, 1), (0, 1), (0, 2), (2, 3))
    assert options[-1] == select_evidence_pair(model, x, prior_scores=prior)


def test_rank_individual_priors_before_rounding_pair_sums():
    prior = torch.tensor([0.0, 1e20, 2.0, 2.0])
    options = evidence_pair_options(EvidenceSetValue(1), torch.zeros(4, 1), prior_scores=prior, strengths=())

    assert options == ((1, 2),)


@pytest.mark.parametrize("strength", [True, -1, 0, 1.01, float("nan")])
def test_reject_invalid_interpolation(strength):
    with pytest.raises(ValueError, match="strength"):
        evidence_pair_options(
            EvidenceSetValue(1), torch.zeros(2, 1), prior_scores=torch.ones(2), strengths=(strength,)
        )


def test_invalid_baseline_is_rejected_even_without_alternatives():
    with pytest.raises(ValueError, match="nonfinite"):
        evidence_pair_options(
            EvidenceSetValue(1),
            torch.zeros(2, 1),
            prior_scores=torch.tensor([1.0, float("inf")]),
            strengths=(),
        )
