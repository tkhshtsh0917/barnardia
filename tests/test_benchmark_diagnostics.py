"""Check missing judgments and incomplete results in comparison diagnostics."""

import pytest

from barnardia.bench.artifacts import Artifact, Ranking
from barnardia.bench.comparison_metrics import compare
from barnardia.bench.diagnostics import add_diagnostics


def report_for(gains: list[int | None], before: list[int], after: list[int]) -> dict:
    docs = [{"id": i, "gain": gain, "text": "private"} for i, gain in enumerate(gains)]
    panel = [{"id": "q", "candidates": docs}]
    baseline, candidate = (
        Artifact([Ranking(indices, 0.1, False, indices[:2])], {}, {}) for indices in (before, after)
    )
    report = compare(panel, baseline, candidate, 2, 100, 42)
    add_diagnostics(report, panel, baseline, candidate)

    return report


@pytest.mark.parametrize(
    ("before", "after", "outcome", "changed"),
    [
        ([0], [1], "loss", True),
        ([0], [2], "tie", True),
        ([1], [1], "tie", False),
        ([3], [1], "unjudged", True),
        ([3], [3], "unjudged", False),
        ([3], [], "missing", True),
        ([], [0], "missing", True),
        ([], [], "missing", False),
    ],
)
def test_first_outcomes(before: list[int], after: list[int], outcome: str, changed: bool) -> None:
    report = report_for([1, 0, 1, None], before, after)
    detail = report["rows"][0]["diagnostics"]
    assert detail["first_outcome"] == outcome
    assert detail["first_changed"] is changed
    assert report["diagnostics"]["first_outcomes"][outcome] == 1
    assert (detail["candidate_first"] is None) == (not after)


def test_unjudged_union_is_stable_and_limited_to_cutoff() -> None:
    report = report_for([None, None, None, None, 1], [2, 0, 3], [0, 1, 3])
    row = report["rows"][0]
    assert row["diagnostics"]["unjudged_ids"] == [2, 0, 1]
    assert report["diagnostics"]["queries_with_unjudged_results"] == 1
    assert "shortlist_loss" not in row["baseline"]
    assert "private" not in str(report)


def test_first_gain_can_be_known_without_a_defined_ndcg() -> None:
    report = report_for([0, 0], [0], [1])
    detail = report["rows"][0]["diagnostics"]
    assert detail["first_outcome"] == "tie"
    assert detail["ndcg_delta"] is None
