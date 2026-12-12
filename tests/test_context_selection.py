import pytest

from barnardia.evidence.selection import LexicalEvidence


def test_marginal_facets_favor_complement():
    evidence = LexicalEvidence.build("出張手当と宿泊上限", ["出張手当", "出張手当", "宿泊上限"])

    assert evidence.select([1.0, 1.0, 1.0], 2, strategy="facets") == [2, 0]


def test_facility_favors_unrepresented_document():
    evidence = LexicalEvidence.build("", ["出張手当", "出張手当", "宿泊上限"])

    assert evidence.select([0.0] * 3, 2, strategy="facility") == [0, 2]


def test_bounds_and_nonfinite_scores():
    evidence = LexicalEvidence.build("", ["", ""])

    assert evidence.select([0, 0], 2, strategy="facets") == [0, 1]
    assert evidence.select([0, 0], 0, strategy="facets") == []
    assert evidence.select([-1e308, 1e308], 1, strategy="facets") == [1]


@pytest.mark.parametrize(
    ("scores", "k", "strategy", "error"),
    [
        ([0], 1, "facets", "one finite relevance score"),
        ([0, float("nan")], 1, "facility", "one finite relevance score"),
        ([0, 0], 3, "facility", "k must fit"),
        ([0, 0], 1, "unknown", "unknown context selection strategy"),
    ],
)
def test_invalid_selection_inputs(scores, k, strategy, error):
    evidence = LexicalEvidence.build("", ["", ""])
    with pytest.raises(ValueError, match=error):
        evidence.select(scores, k, strategy=strategy)
