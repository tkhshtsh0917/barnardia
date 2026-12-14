"""Extract ranked evidence with exact source coordinates and per-intent attribution."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .coverage import _probability
from .spans import Span


@dataclass(frozen=True)
class Passage:
    """One original text and its nonblank sentence intervals, in source order."""

    id: str
    text: str
    spans: tuple[Span, ...]


@dataclass(frozen=True)
class Citation:
    """A copied sentence. Empty intents indicate protected or neighboring context."""

    id: str
    span: Span
    text: str
    intents: tuple[int, ...]


ScoreSentences = Callable[[tuple[str, ...], tuple[Passage, ...]], Sequence[Sequence[float]]]


def sentence_spans(text: str) -> tuple[Span, ...]:
    """Split on line breaks, Japanese terminators and whitespace-delimited English stops."""
    spans = []
    start = 0
    for boundary in re.finditer(r'[\r\n]+|[。！？!?]+[」』”"]*|\.(?=\s|$)|\Z', text):
        end = boundary.end()
        piece = text[start:end]
        if piece.strip():
            spans.append(Span(start + len(piece) - len(piece.lstrip()), start + len(piece.rstrip())))
        start = end

    return tuple(spans)


def ranked_passages(candidates: Sequence[Mapping[str, str]], ids: Sequence[str]) -> tuple[Passage, ...]:
    """Align original documents with unique ranked IDs before sentence scoring."""
    sources = {}
    for candidate in candidates:
        key, text = candidate.get("id"), candidate.get("text")
        if not isinstance(key, str) or not key or key in sources or not isinstance(text, str):
            raise ValueError("expected unique nonempty document IDs and source texts")
        sources[key] = text

    if isinstance(ids, str) or any(i not in sources for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("ranked IDs must be unique and present in the candidates")
    return tuple(Passage(i, sources[i], sentence_spans(sources[i])) for i in ids)


def _citations(
    passage: Passage,
    hits: list[tuple[int, ...]],
    neighbors: int,
    protect: Callable[[str], bool] | None,
) -> list[Citation]:
    chosen = set()
    for j, intents in enumerate(hits):
        if intents:
            chosen.update(range(max(0, j - neighbors), min(len(hits), j + neighbors + 1)))

    result = []
    for j, span in enumerate(passage.spans):
        text = passage.text[span.start : span.stop]
        if j in chosen or (protect and protect(text)):
            result.append(Citation(passage.id, span, text, hits[j]))

    return result


def extract_evidence(
    candidates: Sequence[Mapping[str, str]],
    ranked_ids: Sequence[str],
    intents: Sequence[str],
    score: ScoreSentences,
    *,
    threshold: float,
    neighbors: int = 0,
    protect: Callable[[str], bool] | None = None,
) -> tuple[Citation, ...]:
    """Union intent hits in rank and source order, without changing the ranking.

    The scorer returns one probability row per intent, with columns covering
    all sentences in passage order. Neighbor expansion stays within a source.
    Protected sentences survive even in passages with no positive scores.
    """
    if (
        isinstance(intents, str)
        or not intents
        or any(not isinstance(q, str) or not q.strip() for q in intents)
    ):
        raise ValueError("expected nonempty intents")
    if not _probability(threshold) or threshold == 0 or type(neighbors) is not int or neighbors < 0:
        raise ValueError("expected a threshold in (0, 1] and a nonnegative neighbor count")

    passages = ranked_passages(candidates, ranked_ids)
    width = sum(len(p.spans) for p in passages)
    if not width:
        return ()

    rows = score(tuple(intents), passages)
    if len(rows) != len(intents) or any(len(row) != width or not all(map(_probability, row)) for row in rows):
        raise ValueError("expected an intent by sentence matrix of probabilities")

    hits = [tuple(i for i, row in enumerate(rows) if row[j] >= threshold) for j in range(width)]
    result = []
    offset = 0
    for passage in passages:
        end = offset + len(passage.spans)
        result.extend(_citations(passage, hits[offset:end], neighbors, protect))
        offset = end

    return tuple(result)
