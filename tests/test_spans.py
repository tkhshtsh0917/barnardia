import pytest

from barnardia.evidence.spans import Span, extend_anchor, query_spans


def test_contiguous_preserves_original_source_offsets():
    source = "旧版と適用時期は別の節にあります。\n" * 4 + "宿泊上限は三万円です。"
    spans = query_spans("宿泊上限", source, 17, strategy="contiguous")

    assert len(spans) == 1
    (span,) = spans
    assert "宿泊上限" in source[span.start : span.stop]
    assert span.stop - span.start <= 17


def test_complementary_spans_cover_disjoint_terms():
    source = "宿泊上限は三万円です。" + "。関係のない説明です" * 12 + "精算期限は翌月末です。"
    spans = query_spans("宿泊上限と精算期限", source, 25, strategy="complementary")
    left, right = spans

    assert left.stop <= right.start
    assert sum(s.stop - s.start for s in spans) <= 25
    assert "宿泊上限" in source[left.start : left.stop]
    assert "精算期限" in source[right.start : right.stop]


def test_empty_short_and_invalid_input():
    assert query_spans("", "", 10, strategy="contiguous") == ()
    assert query_spans("", "短文", 10, strategy="contiguous") == (Span(0, 2),)
    with pytest.raises(ValueError, match="invalid span budget"):
        query_spans("質問", "短文", 0, strategy="contiguous")


def test_extension_keeps_anchor_and_recovers_adjacent_text():
    source = "令和7年施行。現在の上限は三万円。"

    assert extend_anchor("施行日と上限", source, Span(7, len(source)), 30) == Span(0, len(source))
    with pytest.raises(ValueError, match="anchor must fit"):
        extend_anchor("上限", source, Span(7, len(source)), 2)
