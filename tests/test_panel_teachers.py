"""Pin the scale, panel boundaries and alignment of relative teacher scores."""

import pytest
import torch

from barnardia.train.panel_teachers import distill_panel_teachers, panel_targets
from barnardia.train.sufficiency import distill_sufficiency


def test_scale_each_query_independently():
    p = torch.tensor([[0.2, 0.8], [0.1, 0.3]])
    scores = torch.tensor([[-202.0, -200.0], [7.0, 7.0]])
    y = panel_targets(p, scores, ranking_weight=0.5)
    expected = torch.tensor([[-1.0, 1.0], [0.0, 0.0]], dtype=torch.double).sigmoid()
    torch.testing.assert_close(y, (p.double() + expected) / 2)
    reverse = panel_targets(p.flip(1), scores.flip(1), ranking_weight=1)
    torch.testing.assert_close(reverse, expected.flip(1))


def test_zero_weight_reproduces_original_student():
    x = torch.eye(4).reshape(2, 2, 4)
    p = torch.tensor([[0.3, 0.8], [0.7, 0.9]])
    actual = distill_panel_teachers(x, p, -p, ranking_weight=0)
    baseline = distill_sufficiency(x.flatten(0, 1), p.flatten())
    torch.testing.assert_close(actual.weight, baseline.weight)


def test_reject_wrong_candidate_axis():
    with pytest.raises(ValueError, match="one feature"):
        distill_panel_teachers(torch.ones(2, 3, 1), torch.ones(3, 2), torch.zeros(3, 2), ranking_weight=0.5)


@pytest.mark.parametrize(
    ("p", "s", "w"),
    [
        ([[0.1]], [[1.0]], 0.5),
        ([[0.0, 2.0]], [[1.0, 1.0]], 0.5),
        ([[0.1, 0.5]], [[1.0, float("nan")]], 0.5),
        ([[0.1, 0.5]], [[1.0, 2.0]], True),
    ],
)
def test_invalid_teachers(p, s, w):
    with pytest.raises(ValueError, match="expected"):
        panel_targets(torch.tensor(p), torch.tensor(s), ranking_weight=w)


@pytest.mark.parametrize("width", [3, 6])
@pytest.mark.parametrize("weight", [0.5, 1.0])
def test_decimal_constants_stay_neutral_beside_informative_panels(width, weight):
    logits = torch.tensor([[-0.1] * width, [0.1] * width, list(range(width))], dtype=torch.double)
    probabilities = torch.full_like(logits, 0.25)

    targets = panel_targets(probabilities, logits, ranking_weight=weight)

    neutral = torch.full_like(targets[:2], 0.25 + weight * 0.25)
    assert torch.equal(targets[:2], neutral)
    assert torch.all(targets[2].diff() > 0)


@pytest.mark.parametrize("field", ["probabilities", "logits", "features"])
def test_reject_non_tensor_inputs(field):
    inputs = dict(probabilities=torch.ones(1, 2), logits=torch.ones(1, 2), features=torch.ones(1, 2, 1))
    inputs[field] = inputs[field].tolist()
    with pytest.raises(ValueError, match="expected"):
        distill_panel_teachers(**inputs, ranking_weight=0.5)


@pytest.mark.parametrize("width", [3, 6])
def test_single_constant_row_has_no_ranking_signal(width):
    scores = torch.full((1, width), -0.1, dtype=torch.double)
    targets = panel_targets(-scores, scores, ranking_weight=1)
    assert torch.equal(targets, torch.full_like(scores, 0.5))


def test_close_but_distinct_logits_keep_their_relative_preference():
    scores = torch.tensor([[1.0, 1.0000000000000002]], dtype=torch.double)
    targets = panel_targets(torch.ones_like(scores), scores, ranking_weight=1)
    torch.testing.assert_close(targets, torch.tensor([[-1.0, 1.0]], dtype=torch.double).sigmoid())


def test_small_relative_differences_survive_a_large_shared_offset():
    steps = torch.arange(4, dtype=torch.double)[None]
    logits = 1.5 + steps * 2**-52
    expected = ((steps - steps.mean()) / steps.std(correction=0)).sigmoid()

    actual = panel_targets(torch.zeros_like(logits), logits, ranking_weight=1)
    torch.testing.assert_close(actual, expected)


def test_extreme_opposite_scores_do_not_overflow():
    max_value = torch.finfo(torch.double).max
    logits = torch.tensor([[-max_value, max_value]], dtype=torch.double)
    actual = panel_targets(torch.zeros_like(logits), logits, ranking_weight=1)
    torch.testing.assert_close(actual, torch.tensor([[-1.0, 1.0]], dtype=torch.double).sigmoid())
