"""Keep retrieval-adjusted ordering identical in execution and report reconstruction."""

from collections.abc import Sequence
from math import isfinite, log2


def validate_weight(weight: float) -> None:
    if type(weight) not in (int, float) or not isfinite(weight) or weight < 0:
        raise ValueError("retrieval weight must be finite and nonnegative")


def shortlist_order(scores: Sequence[float], weight: float) -> list[int]:
    """Return stable positions in descending retrieval-adjusted score order."""
    adjusted = [score - weight * log2(rank) for rank, score in enumerate(scores, 1)]
    if not all(map(isfinite, adjusted)):
        raise ValueError("nonfinite retrieval-adjusted scores")

    return sorted(range(len(scores)), key=adjusted.__getitem__, reverse=True)
