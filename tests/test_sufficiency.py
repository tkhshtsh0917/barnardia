"""Verify selective answer extraction with independent calibration examples."""

import pytest
import torch

from barnardia.evidence.acceptance import acceptance_threshold
from barnardia.train.sufficiency import AnswerSufficiency, fit_sufficiency


def test_fit_and_restore_with_constant_features():
    x = torch.tensor([[1, 0], [1, 2], [1, 4], [1, 6]], dtype=torch.float32)
    y = torch.tensor([False, False, True, True])

    model = fit_sufficiency(x, y)
    restored = AnswerSufficiency(2)
    restored.load_state_dict(model.state_dict())

    assert torch.equal(model(x), restored(x))
    assert torch.equal(restored(x) > 0.5, y)


@pytest.mark.parametrize("labels", [[True, True], [False], [0, 1]])
def test_reject_invalid_labels(labels):
    with pytest.raises(ValueError, match="expected"):
        fit_sufficiency(torch.ones(2, 1), torch.tensor(labels))


def test_nonfinite_inputs():
    with pytest.raises(ValueError, match="nonfinite"):
        AnswerSufficiency(1)(torch.tensor([[float("nan")]]))


def test_threshold_includes_whole_ties_and_recovers_after_an_error():
    assert acceptance_threshold([0.8, 0.8], [True, False], max_error=0) is None
    assert acceptance_threshold([0.8, 0.7, 0.6], [False, True, True], max_error=0.34) == 0.6
    assert acceptance_threshold([1.0, 0.1], [True, False], max_error=0, min_accepted=2) is None


@pytest.mark.parametrize("scores", [[], [False], [1.2], [float("nan")]])
def test_threshold_checks_scores(scores):
    with pytest.raises(ValueError, match="expected"):
        acceptance_threshold(scores, [True], max_error=0.1)
