"""Audit annotated evidence independently of reader answer quality."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CitationAudit:
    """Coverage of accepted evidence sets and validity of the reader's citations."""

    sufficient_context: bool
    valid_references: bool
    sufficient_citations: bool
    exact_citations: bool


def audit_citations(
    alternatives: Sequence[Mapping[str, Sequence[str]]],
    context: Mapping[str, str],
    cited: Sequence[str],
) -> CitationAudit:
    """Check literal quotes in the supplied excerpts, accepting any complete proof.

    Each alternative maps required document IDs to all required quotes.
    Callers must verify the provenance of excerpts and adjudicate the answer
    separately. An empty list of alternatives denotes an unanswerable query.
    """
    if isinstance(cited, str) or any(
        not isinstance(key, str) or not key or not isinstance(text, str) for key, text in context.items()
    ):
        raise ValueError("expected document IDs and text")

    references = set(cited)
    valid = len(references) == len(cited) and references.issubset(context)
    complete = []
    for proof in alternatives:
        if not proof or any(
            not isinstance(key, str)
            or not key
            or isinstance(quotes, str)
            or not quotes
            or any(not isinstance(q, str) or not q.strip() for q in quotes)
            for key, quotes in proof.items()
        ):
            raise ValueError("expected a nonempty proof with nonblank quotes")

        if all(q in context.get(key, "") for key, quotes in proof.items() for q in quotes):
            complete.append(set(proof))

    return CitationAudit(
        sufficient_context=bool(complete),
        valid_references=valid,
        sufficient_citations=valid and any(proof <= references for proof in complete),
        exact_citations=valid and references in complete,
    )
