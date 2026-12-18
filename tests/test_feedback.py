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


@pytest.mark.parametrize("count", [1, 49, 98])
def test_equal_empirical_mass_prefers_first_term_at_cutoff(count):
    result = rm3_query(["q"], [["a"] * count, ["b"]], [0, 0], max_terms=1)
    assert result == {"q": 0.6, "a": 0.4}


def test_cutoff_respects_equal_mass_accumulated_across_documents():
    docs = [list("aaaccccccc"), list("bccccccccc"), list("bbcccccccc")]
    # a contributes 3/10 once, b contributes 1/10 and 2/10 separately.
    result = rm3_query(["q"], docs, [0, 0, 0], max_terms=2)
    assert set(result) == {"q", "a", "c"}


@pytest.mark.parametrize(
    ("query", "docs", "weights"),
    [
        ({"a": 40, "b": 20}, [["a"]], [0]),
        (["q"], [{"a": 20}], [0]),
        (["q"], {("a",): 1}, [0]),
        (["q"], [["a"]], {0: 1}),
        (["q"], [["a"]], b"0"),
        (["q"], [None], [0]),
        (["q"], [["a"]], None),
    ],
)
def test_reject_non_sequence_containers(query, docs, weights):
    with pytest.raises(ValueError, match="expected"):
        rm3_query(query, docs, weights)


def test_cutoff_preserves_a_real_weight_difference():
    result = rm3_query(["q"], [["a"], ["b"]], [-1e-15, 0], max_terms=1)
    assert result == {"q": 0.6, "b": 0.4}


def test_keep_a_preference_smaller_than_one_ulp_at_unit_weight():
    result = rm3_query(["q"], [["a"], ["b"]], [-1e-17, 0], max_terms=1)
    assert result == {"q": 0.6, "b": 0.4}
