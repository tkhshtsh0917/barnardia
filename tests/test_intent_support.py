"""Missing evidence should affect only the unsupported question."""

import pytest

from barnardia.evidence.support import match_intents


def test_support_can_be_shared_or_absent() -> None:
    scores = [[0.2, 0.8], [0.1, 0.2], [0.3, 0.7]]
    assert match_intents(scores, threshold=0.7) == (1, None, 1)
    assert match_intents(scores[::-1], threshold=0.8) == (None, None, 1)


def test_exclude_superseded_sources_without_renumbering() -> None:
    scores = [[0.9, 0.8, 0.8], [0.99, 0.3, 0.1]]
    assert match_intents(scores, threshold=0.5, eligible=[False, True, True]) == (1, None)
    assert match_intents(scores, threshold=0.5, eligible=[False] * 3) == (None, None)
    assert match_intents([[], []], threshold=0.2) == (None, None)


@pytest.mark.parametrize("scores", [[], [[0.5], []], [[float("nan")]], [[True]], [[-0.1]], [[1.01]]])
def test_reject_bad_support(scores: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="question|rectangular"):
        match_intents(scores, threshold=0.9)


def test_reject_invalid_threshold_and_eligibility() -> None:
    with pytest.raises(ValueError, match="threshold"):
        match_intents([[0.3]], threshold=0)
    with pytest.raises(ValueError, match="eligibility"):
        match_intents([[0.3]], threshold=0.7, eligible=[])
