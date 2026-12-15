"""Decide whether each question has a supporting passage."""

from collections.abc import Sequence

from .coverage import _probability


def match_intents(
    support: Sequence[Sequence[float]],
    *,
    threshold: float,
    eligible: Sequence[bool] | None = None,
) -> tuple[int | None, ...]:
    """Return one passage position or None per question, in question order.

    Each row contains independent support estimates in [0, 1] in the
    original passage order. Set eligible to exclude superseded sources.
    A passage may answer several questions. Ties favor the first eligible
    position. Empty panels and insufficient scores produce abstentions.

    Scores should reflect answer sufficiency. Relative ranks alone cannot
    establish whether a question is answerable. A match does not validate
    the claims in a generated answer.
    """
    if not _probability(threshold) or threshold == 0:
        raise ValueError("threshold must be in (0, 1]")

    width = _support_width(support)

    allowed = [True] * width if eligible is None else eligible
    if len(allowed) != width or any(type(value) is not bool for value in allowed):
        raise ValueError("expected one boolean eligibility flag per passage")

    positions = [i for i, valid in enumerate(allowed) if valid]
    return _assign(support, positions, threshold)


def _support_width(support: Sequence[Sequence[float]]) -> int:
    if not support:
        raise ValueError("expected at least one question")

    width = len(support[0])
    if any(len(row) != width or not all(map(_probability, row)) for row in support):
        raise ValueError("expected rectangular support scores in [0, 1]")
    return width


def plan_single_reads(
    support: Sequence[Sequence[float]],
    selected: Sequence[int],
    *,
    threshold: float,
) -> tuple[int | None, ...]:
    """Assign each question to at most one passage in a reranked shortlist.

    Supply the original support matrix and distinct zero-based passage
    indices in presentation order. Remove expired sources before passing
    the shortlist. Ties follow presentation order. A zero threshold
    disables abstention when the shortlist is nonempty.

    Returns:
        Original passage indices in question order. Skip the reader for
        None entries. A passage choice does not validate an extracted answer.
    """
    if not _probability(threshold):
        raise ValueError("expected a threshold in [0, 1]")

    width = _support_width(support)
    if any(type(index) is not int or not 0 <= index < width for index in selected):
        raise ValueError("expected original passage indices")
    if len(set(selected)) != len(selected):
        raise ValueError("expected distinct passages")

    return _assign(support, selected, threshold)


def _assign(
    support: Sequence[Sequence[float]], selected: Sequence[int], threshold: float
) -> tuple[int | None, ...]:
    result = []
    for row in support:
        best = max(selected, key=row.__getitem__, default=None)
        result.append(best if best is not None and row[best] >= threshold else None)
    return tuple(result)
