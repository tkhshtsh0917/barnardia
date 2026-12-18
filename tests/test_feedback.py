"""Verify the feedback distribution independently of any tokenizer or index."""

import math

import pytest

from barnardia.rerank.feedback import rm3_query


def test_weighted_feedback_and_shared_query_terms():
    weights = rm3_query(["a", "a", "b"], [["a", "c"], ["b"]], [math.log(3), 0.0])
    assert weights == pytest.approx({"a": 0.55, "b": 0.3, "c": 0.15})


def test_trim_and_renormalize_only_feedback():
    docs = [["z", "b"], ["a"]]
    assert rm3_query(["x"], docs, [-9999, -9998], max_terms=1) == pytest.approx({"x": 0.6, "a": 0.4})
    assert rm3_query(["x"], docs, [0, -1e6], original_weight=0, max_terms=1) == {"z": 1}
    assert rm3_query(["x"], docs, [0, 0], original_weight=1) == {"x": 1}


@pytest.mark.parametrize(
    ("docs", "weights"), [([], []), ([[]], [0]), ([["a"]], []), ([["a"]], [float("nan")]), (["word"], [0])]
)
def test_malformed_feedback(docs, weights):
    with pytest.raises(ValueError, match="expected"):
        rm3_query(["x"], docs, weights)
