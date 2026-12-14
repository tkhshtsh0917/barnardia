import pytest

from barnardia.evidence.extraction import Citation
from barnardia.evidence.spans import Span
from barnardia.evidence.structure import japanese_links, pack_evidence


def anchor(text, value, intent=0):
    start = text.index(value)
    return Citation("a", Span(start, start + len(value)), value, (intent,))


def test_table_keeps_header_once_and_accounts_for_separators():
    text = "項目|金額\r\n甲|1\n乙|2\n丙|3"
    anchors = [anchor(text, "丙"), anchor(text, "乙"), anchor(text, "丙", 1)]
    result = pack_evidence({"a": text}, anchors, links=japanese_links, max_chars=9)
    assert [c.text for c in result] == ["項目|金額", "丙|3"]
    assert [c.intents for c in result] == [(), (0, 1)]
    assert all(text[c.span.start : c.span.stop] == c.text for c in result)

    assert not pack_evidence({"a": text}, anchors, links=japanese_links, max_chars=8)


def test_follow_links_in_both_directions_and_do_not_cross_blank_lines():
    text = "原則。\nただし、例外。\n明日施行。\n\nQ. いつ？\nA. 今。"
    for phrase in ("原則", "明日"):
        result = pack_evidence({"a": text}, [anchor(text, phrase)], links=japanese_links, max_chars=100)
        assert [c.text for c in result] == text.splitlines()[:3]

    anchors = [anchor(text, "原則"), anchor(text, "今")]
    result = pack_evidence({"a": text}, anchors, links=japanese_links, max_chars=12)
    assert [c.text for c in result] == text.splitlines()[-2:]


def test_custom_dependencies_and_per_document_cost():
    sources = {"b": "B", "a": "A\nX\nC"}
    anchors = [anchor(sources["a"], "C"), Citation("b", Span(0, 1), "B", (0,))]
    result = pack_evidence(sources, anchors, links=lambda lines, i: [0], max_chars=4)
    assert [c.text for c in result] == ["B", "A", "C"]


def test_reject_invalid_anchors_and_dependencies():
    sources = {"a": "A\nB"}
    with pytest.raises(ValueError, match="anchor"):
        pack_evidence(sources, [anchor("C", "C")], links=japanese_links, max_chars=1)

    with pytest.raises(ValueError, match="links"):
        pack_evidence(sources, [anchor("A", "A")], links=lambda *_: [-1], max_chars=1)
