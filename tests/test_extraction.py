"""Exercise extraction on real schedule outputs and ambiguous source text."""

import pytest

from barnardia import WindowReranker
from barnardia.evidence.extraction import extract_evidence, sentence_spans
from barnardia.evidence.spans import Span


def test_schedule_preserves_citation_coordinates_and_occurrences():
    sources = [{"id": "a", "text": "🙂。同じ。同じ。"}, {"id": "b", "text": " First.\r\n Last."}]
    request = {"query": "q", "candidates": sources, "window_size": 2, "quota": 1, "top_k": 2}
    result = WindowReranker(lambda _, pairs: [key for key, _ in reversed(pairs)]).rerank(request)

    def score(intents, passages):
        assert intents == ("one", "two")
        assert [p.id for p in passages] == ["b", "a"]
        return [[0, 0.5, 0, 0, 1], [0, 1, 0, 1, 0]]

    hits = extract_evidence(sources, result["ids"], ["one", "two"], score, threshold=0.5)
    assert [(h.id, h.span, h.intents) for h in hits] == [
        ("b", Span(10, 15), (0, 1)),
        ("a", Span(2, 5), (1,)),
        ("a", Span(5, 8), (0,)),
    ]
    assert [h.text for h in hits] == ["Last.", "同じ。", "同じ。"]


def test_protected_context_and_neighbors_are_not_positive_evidence():
    sources = [{"id": "a", "text": "条件。値！"}, {"id": "b", "text": "別件。附則。"}]
    hits = extract_evidence(
        sources,
        ["a", "b"],
        ["q"],
        lambda *_: [[0, 1, 0, 0]],
        threshold=0.7,
        neighbors=1,
        protect=lambda s: s.startswith("附則"),
    )
    assert [(h.text, h.intents) for h in hits] == [("条件。", ()), ("値！", (0,)), ("附則。", ())]


@pytest.mark.parametrize("bad", [[], [[1, 0]], [[1], [1]], [[True]], [[float("nan")]], [[-1]]])
def test_invalid_support_rejected(bad):
    with pytest.raises(ValueError, match="matrix"):
        extract_evidence([{"id": "x", "text": "x"}], ["x"], ["q"], lambda *_: bad, threshold=1)


@pytest.mark.parametrize("ids", [["gone"], ["x", "x"], "x"])
def test_ambiguous_ids_rejected(ids):
    with pytest.raises(ValueError, match="ranked IDs"):
        extract_evidence([{"id": "x", "text": "x"}], ids, ["q"], lambda *_: [[1]], threshold=1)


def test_empty_context_skips_model():
    assert sentence_spans(" 3.14 m.\n  ") == (Span(1, 8),)
    assert extract_evidence([], [], ["q"], lambda *_: pytest.fail("empty"), threshold=1) == ()
