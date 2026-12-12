"""Query-matched source spans for compact reader contexts."""

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass


def _features(text: str) -> Counter[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return Counter(
        a + b for a, b in zip(normalized, normalized[1:], strict=False) if a.isalnum() and b.isalnum()
    )


@dataclass(frozen=True)
class Span:
    """A half-open character interval in the original source text."""

    start: int
    stop: int


def _windows(text: str, width: int, step: int, start: int = 0) -> list[Span]:
    last = max(start, len(text) - width)
    return [Span(i, min(len(text), i + width)) for i in sorted({*range(start, last + 1, step), last})]


def _candidates(text: str, width: int, strategy: str) -> list[Span]:
    spans = set(_windows(text, width, max(1, width // 3)))

    # Try the starts and ends of clauses, lines and sentences without
    # normalizing the source or dropping the table's original separators.
    for match in re.finditer(r"[^\s。！？]+(?:[。！？]|$)|[^\r\n]+", text):
        start, stop = match.span()
        spans.add(Span(start, min(start + width, len(text))))
        spans.add(Span(max(0, stop - width), stop))
        if stop - start <= width and strategy == "complementary":
            spans.add(Span(start, stop))

    return sorted(spans, key=lambda s: (s.start, s.stop))


def query_spans(query: str, source: str, max_chars: int, *, strategy: str) -> tuple[Span, ...]:
    """Select one contiguous window or at most two disjoint source spans.

    `max_chars` limits source characters. Callers must count separators,
    document labels and the final chat template against their token budget.
    """
    if max_chars < 1 or strategy not in {"contiguous", "complementary"}:
        raise ValueError("invalid span budget or strategy")
    if not source:
        return ()
    if len(source) <= max_chars:
        return (Span(0, len(source)),)

    query_features = _features(query)
    if not query_features:
        return (Span(0, max_chars),)

    def rank(windows: list[Span], covered: set[str]) -> tuple[Span, set[str]]:
        features = [_features(source[s.start : s.stop]).keys() & query_features.keys() for s in windows]
        frequencies = Counter(g for matches in features for g in sorted(matches))

        weights = {g: 1 + math.log((len(windows) + 1) / (n + 1)) for g, n in frequencies.items()}

        return max(
            zip(windows, features, strict=True),
            key=lambda item: (
                sum(weights[g] * (0.25 if g in covered else 1) for g in sorted(item[1]))
                * (item[0].stop - item[0].start) ** -0.15,
                -item[0].start,
                item[0].stop,
            ),
        )

    if strategy == "contiguous" or max_chars < 12:
        first, _ = rank(_candidates(source, max_chars, strategy), set())
        return (first,)

    primary, covered = rank(_candidates(source, max_chars * 2 // 3, strategy), set())
    remaining = max_chars - (primary.stop - primary.start)
    secondary = [
        span
        for span in _candidates(source, remaining, strategy)
        if span.stop <= primary.start or span.start >= primary.stop
    ]

    if not secondary:
        return (primary,)

    second, extra = rank(secondary, covered)
    if not extra.difference(covered):
        first, _ = rank(_candidates(source, max_chars, "contiguous"), set())
        return (first,)

    return tuple(sorted((primary, second), key=lambda span: span.start))


def extend_anchor(query: str, source: str, anchor: Span, max_chars: int) -> Span:
    """Extend an already selected source span without dropping any of it."""
    if not 0 <= anchor.start < anchor.stop <= len(source) or max_chars < anchor.stop - anchor.start:
        raise ValueError("anchor must fit the source and character budget")

    radius = max_chars - (anchor.stop - anchor.start)
    terms = _features(query).keys() - _features(source[anchor.start : anchor.stop]).keys()

    candidates = []
    for left in (radius // 4, radius // 2, radius * 3 // 4):
        start = max(0, anchor.start - left)
        stop = min(len(source), start + max_chars)
        start = max(0, stop - max_chars)
        extra = source[start : anchor.start] + " " + source[anchor.stop : stop]
        candidates.append((Span(start, stop), len(_features(extra).keys() & terms)))

    return max(candidates, key=lambda candidate: candidate[1])[0]
