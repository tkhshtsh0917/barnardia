"""Exercise scored windows through the installed PyO3 extension."""

import math

import pytest

from barnardia import WindowReranker
from barnardia.decision import scored_blitz

WINDOWS = {
    (0, 1, 2): [0.75, 0.75, 0.0],
    (3, 4, 5): [0.5, 1.0, 0.875],
    (0, 4, 1): [0.75, 0.5, 0.875],
    (2, 4, 5): [0.625, 0.375, 1.0],
    (5, 1, 0): [0.25, 0.5, 0.25],
}


def test_cycle_resolution_changes_next_window():
    def rank(query, pairs):
        scores = WINDOWS[tuple(int(key) for key, _ in pairs)]
        return [pairs[i][0] for i in sorted(range(len(pairs)), key=lambda i: -scores[i])]

    original = WindowReranker(rank).rerank(
        {
            "query": "q",
            "schedule": "blitz",
            "window_size": 3,
            "top_k": 3,
            "candidates": [{"id": str(i), "text": "doc"} for i in range(6)],
        }
    )
    options = dict(window_size=3, top_k=3, max_calls=5)
    baseline = scored_blitz(6, WINDOWS.__getitem__, margin=math.inf, **options)

    assert baseline == [int(key) for key in original["ids"]]
    assert baseline == [0, 1, 2]
    assert scored_blitz(6, WINDOWS.__getitem__, margin=0.1, **options) == [1, 5, 0]


def test_exhaustion_prevents_the_next_call():
    visited = []

    def score(indices):
        visited.append(indices)
        return WINDOWS[indices]

    with pytest.raises(RuntimeError, match="budget"):
        scored_blitz(6, score, margin=0.1, window_size=3, top_k=3, max_calls=4)
    assert visited == list(WINDOWS)[:4]


@pytest.mark.parametrize("scores", [[True, 0], [0], [math.inf, 1], [0, -1], [0, math.nan]])
def test_scores_require_complete_probabilities(scores):
    with pytest.raises(ValueError, match="probability"):
        scored_blitz(2, lambda _: scores, margin=0, window_size=2, top_k=1, max_calls=1)


def test_validate_before_scoring():
    for size, margin in [(257, 0), (1, 0), (2, math.nan), (2, -1)]:
        with pytest.raises(ValueError, match="margin|size"):
            scored_blitz(size, pytest.fail, margin=margin, window_size=2, top_k=2, max_calls=1)


def test_documented_budget_depends_on_panel_size():
    def score(indices):
        return [1 / (i + 1) for i in indices]

    options = dict(window_size=4, top_k=3, margin=0.1)
    assert scored_blitz(10, score, max_calls=12, **options) == [0, 1, 2]

    with pytest.raises(RuntimeError, match="budget"):
        scored_blitz(32, score, max_calls=12, **options)
    assert scored_blitz(32, score, max_calls=13, **options) == [0, 1, 2]
