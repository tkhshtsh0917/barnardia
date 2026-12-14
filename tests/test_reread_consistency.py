"""Reject follow-up answers that omit or alter critical details."""

import pytest

from barnardia.evidence.consistency import AnswerFacts, consistent_reread


def extract(text):
    values = frozenset(word for word in text.split() if word[0].isdigit())
    markers = frozenset(text.split()) & {"unless", "not"}
    return AnswerFacts(values, markers)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("pay 20USD unless exempt", True),
        ("pay 20EUR unless exempt", False),
        ("pay 20USD", False),
        ("pay 20USD unless exempt within 5d", False),
        ("do not pay 20USD unless exempt", False),
        ("pay unless exempt", False),
        (" ", False),
    ],
)
def test_amount_unit_and_qualifiers(answer, expected):
    source = "pay 20USD unless exempt"
    assert consistent_reread("pay 20USD", answer, source, extract=extract) is expected


def test_quote_must_be_contiguous_and_literal():
    source = "terms apply, pay 30USD within 2d"
    assert consistent_reread("30USD", "pay 30USD within 2d", source, extract=extract, require_quote=True)
    assert not consistent_reread("30USD", "pay 30USD 2d", source, extract=extract, require_quote=True)


def test_invalid_labels_or_extractors():
    with pytest.raises(ValueError, match="fact labels"):
        AnswerFacts(frozenset({" "}), frozenset())

    with pytest.raises(ValueError, match="AnswerFacts"):
        consistent_reread("a", "b", "c", extract=lambda _: None)


def test_empty_values_cannot_prove_relevance():
    assert consistent_reread("unrelated", "another topic", "source", extract=extract)
    assert not consistent_reread("unrelated", "another topic", "source", extract=extract, require_quote=True)
