"""Select evidence from per-intent support estimates with explicit abstention."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class EvidenceSelection:
    """Candidate offsets and intent offsets still lacking adequate support."""

    indices: tuple[int, ...]
    missing: tuple[int, ...]


def _probability(value: float) -> bool:
    return type(value) in (float, int) and 0 <= value <= 1 and isfinite(value)


def select_evidence(support: Sequence[Sequence[float]], limit: int, *, threshold: float) -> EvidenceSelection:
    """Cover intents greedily using a matrix indexed by intent, then candidate.

    Only scores at or above the positive threshold count. A candidate can
    support several intents. Stop when there is no further coverage or the
    budget runs out. Equal marginal scores preserve input order.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("expected a nonnegative integer limit")
    if not _probability(threshold) or threshold == 0:
        raise ValueError("threshold must be in (0, 1]")
    if not support:
        raise ValueError("expected at least one intent")

    width = len(support[0])
    if any(len(row) != width or not all(map(_probability, row)) for row in support):
        raise ValueError("expected rectangular support scores in [0, 1]")

    missing = list(range(len(support)))
    selected: list[int] = []
    while missing and len(selected) < limit and width:
        gains = [sum(support[i][j] for i in missing if support[i][j] >= threshold) for j in range(width)]
        best = max(range(width), key=gains.__getitem__)
        if not gains[best]:
            break

        selected.append(best)
        missing = [i for i in missing if support[i][best] < threshold]

    return EvidenceSelection(tuple(selected), tuple(missing))
