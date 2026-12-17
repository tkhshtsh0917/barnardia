"""Verify selective answer extraction with independent calibration examples."""

import pytest
import torch

from barnardia.evidence.acceptance import acceptance_threshold, retention_threshold
from barnardia.train.sufficiency import AnswerSufficiency, distill_sufficiency, fit_sufficiency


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


def test_retention_threshold_keeps_ties_and_prefers_more_correct_answers():
    p = [0.9, 0.8, 0.8, 0.5, 0.5, 0.1]
    y = [True, False, True, False, False, True]
    assert retention_threshold(p, y, min_retention=1 / 3) == 0.8
    assert retention_threshold(p, y, min_retention=0.95) == 0.1


@pytest.mark.parametrize(
    ("scores", "labels", "floor"),
    [([0.5], [False], 1.0), ([0.5], [True], 0.0), ([1.1], [True], 1.0), ([0.2], [], 0.5)],
)
def test_invalid_retention(scores, labels, floor):
    with pytest.raises(ValueError, match="retention|expected"):
        retention_threshold(scores, labels, min_retention=floor)


def test_distill_intercept_and_detach():
    x = torch.ones(3, 2, requires_grad=True)
    teacher = torch.tensor([0.1, 0.2, 0.3], requires_grad=True)
    model = distill_sufficiency(x, teacher)

    assert torch.allclose(model(x), torch.full((3,), 0.2, dtype=torch.float64), atol=1e-5)
    assert x.grad is None
    assert teacher.grad is None


def test_binary_teacher_matches_supervision():
    x = torch.tensor([[1.0], [2.0], [3.0]])
    teacher = torch.tensor([0.0, 1.0, 1.0])

    assert torch.equal(distill_sufficiency(x, teacher)(x), fit_sufficiency(x, teacher.bool())(x))


@pytest.mark.parametrize("labels", [[1.0], [1, 0], [0.0, 0.0], [1.0, 1.0], [-0.1, 1.0], [0.2, float("nan")]])
def test_reject_invalid_teacher(labels):
    with pytest.raises(ValueError, match="expected"):
        distill_sufficiency(torch.ones(2, 1), torch.tensor(labels))


def test_distill_inference_mode_predictions():
    features = torch.arange(4, dtype=torch.float64).reshape(-1, 1)
    teacher = fit_sufficiency(features, torch.tensor([False, False, True, True]))
    with torch.inference_mode():
        probabilities = teacher(features)

    assert probabilities.is_inference()
    student = distill_sufficiency(features, probabilities)
    reference = distill_sufficiency(features, probabilities.clone())
    assert torch.equal(student(features), reference(features))


def test_fit_on_cpu_under_a_different_default_device():
    features = torch.tensor([[1.0], [2.0]])
    correct = torch.tensor([False, True])
    probabilities = correct.double()

    with torch.device("meta"):
        supervised = fit_sufficiency(features, correct)
        distilled = distill_sufficiency(features, probabilities)

    for model in (supervised, distilled):
        assert all(buffer.device.type == "cpu" for buffer in model.buffers())
    assert torch.equal(supervised(features), distilled(features))
