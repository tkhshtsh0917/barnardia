"""Pack linked source lines without splitting a unit to meet the budget."""

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from .extraction import Citation
from .spans import Span

LineLinks = Callable[[tuple[str, ...], int], Iterable[int]]


def japanese_links(lines: tuple[str, ...], index: int) -> set[int]:
    """Link local Japanese rule qualifiers, FAQ answers and pipe-table headers.

    The first contiguous row is assumed to be the header. Override the
    callback for headerless tables, other languages or structured metadata.
    """
    linked = set()
    if "|" in lines[index]:
        head = index
        while head and "|" in lines[head - 1]:
            head -= 1
        linked.add(head)

    for left in (index - 1, index):
        if left < 0 or left + 1 >= len(lines):
            continue
        before, after = lines[left : left + 2]
        if not before or not after:
            continue

        if (
            re.match(r"^(ただし|但し|なお、|前項|この限り|ただ、)", after)
            or re.search(r"施行|適用開始|から適用", before + "\n" + after)
            or (re.match(r"^[QＱ][.．:：]", before) and re.match(r"^[AＡ][.．:：]", after))
        ):
            linked.update((left, left + 1))
    return linked


@dataclass(frozen=True)
class _Lines:
    spans: tuple[Span, ...]
    texts: tuple[str, ...]


def _lines(source: str) -> _Lines:
    spans = []
    offset = 0
    for line in source.splitlines(keepends=True):
        spans.append(Span(offset, offset + len(line.rstrip())))
        offset += len(line)
    return _Lines(tuple(spans), tuple(source[s.start : s.stop].strip() for s in spans))


def _closure(lines: _Lines, index: int, links: LineLinks) -> set[int]:
    pending = [index]
    group = set()
    while pending:
        i = pending.pop()
        if type(i) is not int or not 0 <= i < len(lines.spans) or not lines.texts[i]:
            raise ValueError("links must reference nonblank source lines")
        if i not in group:
            group.add(i)
            pending.extend(links(lines.texts, i))
    return group


def _locate(lines: _Lines, anchor: Citation, source: str) -> int:
    start, stop = anchor.span.start, anchor.span.stop
    if 0 <= start < stop <= len(source) and source[start:stop] == anchor.text and anchor.text.strip():
        for i, span in enumerate(lines.spans):
            if span.start <= start and stop <= span.stop:
                return i
    raise ValueError("expected an exact single-line anchor from the original source")


def pack_evidence(
    sources: Mapping[str, str],
    anchors: Sequence[Citation],
    *,
    max_chars: int,
    links: LineLinks,
) -> tuple[Citation, ...]:
    """Greedily admit anchors and their transitive dependencies in priority order.

    Return source lines in mapping order, then offset order. Count one newline
    between lines of the same document. Document labels and prompt overhead
    are external to this character budget. Dependencies have no inferred intents.
    """
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("expected a positive character budget")

    documents = {key: _lines(text) for key, text in sources.items()}
    chosen: dict[str, set[int]] = {key: set() for key in sources}
    intents: dict[tuple[str, int], set[int]] = {}
    remaining = max_chars
    for anchor in anchors:
        key = anchor.id
        if key not in sources:
            raise ValueError("unknown anchor source")
        lines = documents[key]
        index = _locate(lines, anchor, sources[key])
        extra = _closure(lines, index, links) - chosen[key]

        cost = sum(lines.spans[i].stop - lines.spans[i].start + 1 for i in extra)
        if extra and not chosen[key]:
            cost -= 1
        if cost <= remaining:
            remaining -= cost
            chosen[key].update(extra)
            intents.setdefault((key, index), set()).update(anchor.intents)

    result = []
    for key, indices in chosen.items():
        for i in sorted(indices):
            span = documents[key].spans[i]
            text = sources[key][span.start : span.stop]
            result.append(Citation(key, span, text, tuple(sorted(intents.get((key, i), ())))))
    return tuple(result)
