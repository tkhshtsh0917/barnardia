"""Ranking metrics and evidence selectors in the Python binding."""

from __future__ import annotations

import pytest

from barnardia import (
    alpha_ndcg_at_k,
    ndcg_at_k,
    select_facility_location,
    select_mmr,
    select_required_coverage,
    select_udcg_fixed,
    select_xquad,
    udcg_fixed,
)


def test_metrics() -> None:
    assert ndcg_at_k(["a"], [("a", 1.0), ("b", 2.0)], 1) == 0.5
    assert ndcg_at_k(["a"], [("a", 0.0)], 1) is None
    assert udcg_fixed([(0.9, True), (0.9, False)]) == pytest.approx(0.5744425168, abs=5e-8, rel=0)
    assert select_udcg_fixed([("a", 0.9), ("b", -0.9), ("c", 0.3)], 2) == ["a", "c"]
    with pytest.raises(ValueError, match="nonempty selection"):
        udcg_fixed([])


def test_alpha_ndcg() -> None:
    qrels = [
        ("a", [True, True, False, False]),
        ("b", [True, False, True, False]),
        ("c", [False, True, False, True]),
    ]
    _, _, score, exact = alpha_ndcg_at_k(["b", "c"], qrels, 2, alpha=1.0)

    assert score == pytest.approx(1.0, abs=5e-8, rel=0)
    assert exact
    assert alpha_ndcg_at_k(["b", "c"], qrels, 2, alpha=1.0, exact_ideal=False)[2] > 1.0


def test_facility_location_selection() -> None:
    candidates = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    coverage = [[1.0, 0.9, 0.0], [0.0, 0.1, 1.0]]

    assert select_facility_location(candidates, coverage, [1.0, 1.0], 2, 0.0) == ["a", "c"]
    with pytest.raises(ValueError, match="one row per reference"):
        select_facility_location(candidates, coverage, [1.0], 2, 0.0)


def test_xquad_and_required_coverage() -> None:
    candidates = [("a", 1.0), ("b", 0.99), ("c", 0.4)]
    probabilities = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    assert select_xquad(candidates, probabilities, [0.5, 0.5], 2, 1.0) == ["a", "c"]
    with pytest.raises(ValueError, match="intent probabilities"):
        select_xquad(candidates, probabilities, [0.2, 0.2], 2, 1.0)
    required = [[True, True, False], [False, False, True]]
    assert select_required_coverage(candidates, required, [3, 1, 3], 4, 2) == ["b", "c"]
    assert select_required_coverage(candidates, required, [3, 1, 3], 3, 2) is None
    with pytest.raises(ValueError, match="coverage rows"):
        select_required_coverage(candidates, [[True]], [3, 1, 3], 4, 2)


def test_mmr_selection() -> None:
    scores = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    similarities = [[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]]

    assert select_mmr(scores, similarities, 2, lambda_=0.5) == ["a", "c"]
    with pytest.raises(ValueError, match="square matrix"):
        select_mmr(scores, [[1.0]], 1, lambda_=0.5)
