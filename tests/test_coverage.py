"""Exercise stopping and partial coverage without a model dependency."""

import pytest

from barnardia.evidence.coverage import EvidenceSelection, select_evidence


def test_shared_support_uses_one_slot_and_stops() -> None:
    support = [[0.95, 0.6, 0.0], [0.1, 0.6, 0.9]]

    assert select_evidence(support, 5, threshold=0.6) == EvidenceSelection((1,), ())


def test_budget_and_missing_intent_are_visible() -> None:
    support = [[0.7, 0.1], [0.0, 0.9], [0.4, 0.3]]

    assert select_evidence(support, 0, threshold=0.5) == EvidenceSelection((), (0, 1, 2))
    assert select_evidence(support, 1, threshold=0.5) == EvidenceSelection((1,), (0, 2))
    assert select_evidence(support, 5, threshold=0.5) == EvidenceSelection((1, 0), (2,))


def test_ties_and_empty_pools() -> None:
    assert select_evidence([[0.5, 0.5]], 2, threshold=0.5).indices == (0,)
    assert select_evidence([[], []], 2, threshold=0.5) == EvidenceSelection((), (0, 1))
    assert select_evidence([[0.2]], 1, threshold=0.5) == EvidenceSelection((), (0,))


@pytest.mark.parametrize("scores", [[], [[0.1], []], [[float("nan")]], [[-1]], [[1.5]], [[True]]])
def test_invalid_support(scores: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="expected|threshold"):
        select_evidence(scores, 2, threshold=0.5)


@pytest.mark.parametrize(("limit", "threshold"), [(-1, 0.5), (True, 0.5), (1, 0), (1, float("inf"))])
def test_invalid_policy(limit: int, threshold: float) -> None:
    with pytest.raises(ValueError, match="expected|threshold"):
        select_evidence([[1.0]], limit, threshold=threshold)
