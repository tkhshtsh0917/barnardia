"""Verify recall and the attainable rank score after first-stage selection."""

from math import log2

import pytest

from barnardia.bench.shortlist import shortlist_metrics


def test_missing_positive_lowers_ceiling_when_it_could_score_in_top_k():
    stats = shortlist_metrics([1, None, 0, 1], [0, 2, 1, 3], 3, 2)

    assert stats[:3] == (2, 1, 0.5)
    assert stats.rank_ceiling == pytest.approx(1 / (1 + 1 / log2(3)), abs=5e-8, rel=0)


def test_ceiling_is_one_if_enough_positives_remain():
    stats = shortlist_metrics([1, 1, 1, 0], [1, 2, 3, 0], 3, 2)

    assert stats.recall == 2 / 3
    assert stats.rank_ceiling == 1.0


def test_zero_positive_is_undefined_and_short_windows_can_bypass():
    assert shortlist_metrics([None, 0], [1, 0], 20, 10) == (0, 0, None, None)
    assert shortlist_metrics([1], [0], 20, 10) == (1, 1, 1.0, 1.0)


def test_duplicate_candidate_or_incompatible_cutoff_is_rejected():
    with pytest.raises(ValueError, match="each candidate"):
        shortlist_metrics([0, 1], [0, 0], 2, 1)
    with pytest.raises(ValueError, match="cutoff"):
        shortlist_metrics([0, 1], [0, 1], 1, 2)


@pytest.mark.parametrize("gain", [True, False, 1.0, 0.0])
def test_shortlist_rejects_noninteger_judgments(gain) -> None:
    with pytest.raises(ValueError, match="integer 0 or 1"):
        shortlist_metrics([gain], [0], 1, 1)
