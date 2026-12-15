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
