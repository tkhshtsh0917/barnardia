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
