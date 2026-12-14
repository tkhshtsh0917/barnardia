"""Check whether a follow-up answer preserves specified source constraints."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class AnswerFacts:
    """Normalized values including units, and markers for negation or exceptions.

    Extract facts for the claim in question. Include the semantic role in
    each value where necessary, e.g. "filing deadline:10 working days".
    """

    values: frozenset[str]
    qualifiers: frozenset[str]

    def __post_init__(self) -> None:
        for group in (self.values, self.qualifiers):
            if not isinstance(group, frozenset) or any(
                not isinstance(v, str) or not v.strip() for v in group
            ):
                raise ValueError("expected frozensets of nonblank fact labels")


def consistent_reread(
    original: str,
    followup: str,
    passage: str,
    *,
    extract: Callable[[str], AnswerFacts],
    require_quote: bool = False,
) -> bool:
    """Reject changed values, unsupported additions and missing source qualifiers.

    Call only for two answers citing the same eligible passage. The new
    answer must include every value from the first, introduce only values
    from the source and match its qualifier set. A quote must occur as a
    contiguous literal substring. Blank text never qualifies.

    This check cannot establish relevance or entailment. Its sensitivity
    depends on the caller's language- and domain-specific extractor.
    """
    if type(require_quote) is not bool or not all(isinstance(s, str) for s in (original, followup, passage)):
        raise ValueError("expected three texts and a boolean quote flag")
    if not all(s.strip() for s in (original, followup, passage)):
        return False
    if require_quote and followup not in passage:
        return False

    before, after, evidence = map(extract, (original, followup, passage))
    if not all(isinstance(item, AnswerFacts) for item in (before, after, evidence)):
        raise ValueError("extract must return AnswerFacts")

    return before.values <= after.values <= evidence.values and after.qualifiers == evidence.qualifiers
