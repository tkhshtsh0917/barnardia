"""Measure how much judged relevance survives a reranker's first stage."""

from math import log2
from typing import NamedTuple


class ShortlistMetrics(NamedTuple):
    positives: int
    retained: int
    recall: float | None
    rank_ceiling: float | None


def shortlist_metrics(
    gains: list[int | None], order: list[int], shortlist: int, cutoff: int
) -> ShortlistMetrics:
    """Compute positive recall and the nDCG ceiling within the shortlist.

    Only binary positive judgments contribute. Unjudged candidates carry no
    gain. With no positives, recall and the ceiling are undefined. The ceiling
    assumes every retained positive ranks above every other candidate. It
    applies to a cascade that keeps its shortlist ahead of the first-stage tail.
    """
    if shortlist < cutoff or cutoff < 1:
        raise ValueError("expected shortlist >= cutoff >= 1")
    if len(order) != len(gains) or set(order) != set(range(len(gains))):
        raise ValueError("order must contain each candidate index once")
    if any(gain not in (0, 1, None) for gain in gains):
        raise ValueError("expected binary judgments or null")

    positives = gains.count(1)
    retained = sum(gains[i] == 1 for i in order[:shortlist])
    if not positives:
        return ShortlistMetrics(0, 0, None, None)

    discounts = [1 / log2(rank + 1) for rank in range(1, min(cutoff, positives) + 1)]
    ceiling = sum(discounts[:retained]) / sum(discounts)

    return ShortlistMetrics(positives, retained, retained / positives, ceiling)
