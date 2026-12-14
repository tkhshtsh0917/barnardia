"""Check citation decisions independently of any reader implementation."""

import pytest

from barnardia.evidence.reread import ReadPlan, plan_rereads


def test_disagreement_never_reassigns_an_existing_answer():
    plan = plan_rereads(
        [[0.8, 0.1], [0.1, 0.95], [0.6, 0.1]], [0, 0, 0], threshold=0.7, retry_floor=0.2, budget=1
    )

    assert plan == ReadPlan((0, None, None), ((1, 1),))


def test_superseded_citations_only_retry_with_eligible_evidence():
    plan = plan_rereads(
        [[1, 0.3], [1, 0.3], [1, 0.1], [1, 0.8]],
        [0, 1, 0, None],
        threshold=0.8,
        retry_floor=0.3,
        budget=3,
        eligible=[False, True],
    )

    assert plan == ReadPlan((None,) * 4, ((0, 1), (1, 1)))


@pytest.mark.parametrize("budget", [0, 1])
def test_empty_evidence_and_zero_budget(budget):
    assert plan_rereads([[]], [None], threshold=1, retry_floor=1, budget=budget) == ReadPlan((None,), ())

    plan = plan_rereads([[0.4]], [0], threshold=0.5, retry_floor=0.4, budget=budget)
    assert plan.accepted == (None,)
    assert plan.pending == ((0, 0),)[:budget]


@pytest.mark.parametrize("citations", [[], [1], [True], [-1], [0, 0]])
def test_invalid_citations(citations):
    with pytest.raises(ValueError, match="passage position"):
        plan_rereads([[1]], citations, threshold=1, retry_floor=1, budget=1)


@pytest.mark.parametrize(("floor", "budget"), [(0.6, 1), (0, 1), (0.1, -1), (0.1, True)])
def test_invalid_policy(floor, budget):
    with pytest.raises(ValueError, match="threshold|budget|floor"):
        plan_rereads([[1]], [0], threshold=0.5, retry_floor=floor, budget=budget)
