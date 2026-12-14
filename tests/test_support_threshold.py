"""Verify development threshold selection against the inference rule."""

import pytest

from barnardia.evidence.calibration import support_threshold
from barnardia.evidence.support import match_intents


def test_balance_classes_and_require_correct_source() -> None:
    scores = [[0.9], [0.8, 0.8], [0.6], [0.75], [0.2], [0.1], [0.1]]
    labels = [[True], [False, True], [True], [False], [False], [False], [False]]
    threshold = support_threshold(scores, labels)
    assert threshold == 0.6
    assert match_intents([[0.6], [0.2]], threshold=threshold) == (0, None)


def test_conservative_ties_and_unavoidable_acceptance() -> None:
    assert support_threshold([[0.6], [0.6]], [[True], [False]]) == 1
    assert support_threshold([[0.6], [1]], [[True], [False]]) == 0.6
    assert support_threshold([[0], [0]], [[True], [False]]) == 1
    assert support_threshold([[0.8, 0.8], [0.5]], [[False, True], [False]]) == 1


@pytest.mark.parametrize(
    ("scores", "labels"),
    [
        ([], []),
        ([[0.2]], []),
        ([[0.1]], [[True]]),
        ([[]], [[]]),
        ([[float("nan")]], [[True]]),
        ([[0.1]], [[1]]),
        ([[0.1]], [[False, True]]),
    ],
)
def test_invalid_development_panels(scores: list, labels: list) -> None:
    with pytest.raises(ValueError, match="expected"):
        support_threshold(scores, labels)
