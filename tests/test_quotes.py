"""Exercise extractive attribution without an external reader."""

import pytest

from barnardia.evidence.quotes import resolve_quote


@pytest.mark.parametrize(("citation", "expected"), [(0, 1), (1, 1), (None, None)])
def test_unique_source_preserves_abstention(citation, expected):
    assert resolve_quote("東京", ["大阪", "東京"], citation, [0.9, 0.5], threshold=0.5) == expected


def test_multiple_sources_do_not_override_a_valid_citation():
    texts = ["A", "B", "B"]
    scores = [1.0, 1.0, 1.0]

    assert resolve_quote("B", texts, 2, scores, threshold=0) == 2
    assert resolve_quote("B", texts, 0, scores, threshold=0) is None


@pytest.mark.parametrize("quote", ["", " ", "ABC", "12"])
def test_quote_must_appear_literally_in_supported_passage(quote):
    assert resolve_quote(quote, ["ＡＢＣ", "12"], 0, [1.0, 0.4], threshold=0.5) is None


@pytest.mark.parametrize("citation", [-1, True, 1])
def test_out_of_range_citation(citation):
    with pytest.raises(ValueError, match="index"):
        resolve_quote("X", ["X"], citation, [1.0], threshold=0)


@pytest.mark.parametrize("scores", [[], [float("nan")], [2.0]])
def test_invalid_support(scores):
    with pytest.raises(ValueError, match="probabilities"):
        resolve_quote("X", ["X"], 0, scores, threshold=0)
