"""Calibrate when a reader can be skipped after extraction."""

from collections.abc import Sequence

from .coverage import _probability


def acceptance_threshold(
    probabilities: Sequence[float],
    correct: Sequence[bool],
    *,
    max_error: float,
    min_accepted: int = 1,
) -> float | None:
    """Maximize development coverage under an empirical accepted-answer error cap.

    Tied scores must be accepted together. Return None to always use the reader
    if no threshold qualifies. The cap is not a guarantee on unseen inputs.
    """
    if not _probability(max_error) or type(min_accepted) is not int or min_accepted < 1:
        raise ValueError("invalid acceptance constraints")
    if not len(probabilities) or len(probabilities) != len(correct):
        raise ValueError("expected aligned nonempty sequences")
    if not all(map(_probability, probabilities)) or any(type(label) is not bool for label in correct):
        raise ValueError("expected probabilities and boolean labels")

    ranked = sorted(zip(probabilities, correct, strict=True), reverse=True)
    threshold = None
    errors = 0
    for count, (score, label) in enumerate(ranked, 1):
        errors += not label
        if count < len(ranked) and ranked[count][0] == score:
            continue
        if count >= min_accepted and errors / count <= max_error:
            threshold = score

    return threshold


def retention_threshold(
    probabilities: Sequence[float], correct: Sequence[bool], *, min_retention: float
) -> float:
    """Maximize correct minus incorrect answers under a correct-answer retention floor.

    Use held-out or out-of-fold predictions for non-abstaining responses.
    Apply the threshold inclusively. Prefer more correct answers on ties.
    The floor is empirical, so recheck retention on independent queries.
    """
    if not _probability(min_retention) or min_retention == 0:
        raise ValueError("expected retention in (0, 1]")
    if not len(probabilities) or len(probabilities) != len(correct):
        raise ValueError("expected aligned nonempty sequences")
    if not all(map(_probability, probabilities)) or any(type(label) is not bool for label in correct):
        raise ValueError("expected probabilities and boolean labels")
    if not any(correct):
        raise ValueError("retention requires at least one correct answer")

    ranked = sorted(zip(probabilities, correct, strict=True), reverse=True)
    total = sum(correct)
    hits = 0
    best = None
    for count, (score, label) in enumerate(ranked, 1):
        hits += label
        if count < len(ranked) and ranked[count][0] == score:
            continue
        if hits / total >= min_retention:
            candidate = (2 * hits - count, hits, score)
            if best is None or candidate > best:
                best = candidate

    assert best is not None
    return best[2]
