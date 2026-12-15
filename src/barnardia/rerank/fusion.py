"""Combine retrieved candidate IDs before reranking."""

from collections.abc import Sequence
from math import fsum, isfinite


def fuse_rankings(
    rankings: Sequence[Sequence[str]], *, limit: int, weights: Sequence[float] | None = None, k: int = 60
) -> list[str]:
    """Return up to limit distinct IDs by weighted reciprocal rank fusion.

    Each retriever contributes weight / (k + one-based rank). Ties keep
    first appearance across lists. Use a shared document ID namespace.
    """
    if type(limit) is not int or limit < 1 or type(k) is not int or k < 0:
        raise ValueError("expected a positive limit and a nonnegative integer k")
    if not rankings or isinstance(rankings, (str, bytes)):
        raise ValueError("expected one or more rankings")

    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("expected one weight per ranking")

    terms: dict[str, list[float]] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if type(weight) not in (int, float) or not isfinite(weight) or weight <= 0:
            raise ValueError("expected finite positive weights")
        if isinstance(ranking, (str, bytes)):
            raise ValueError("expected a sequence of IDs")

        seen = set()
        for rank, key in enumerate(ranking, 1):
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError("expected distinct nonblank string IDs within each ranking")
            seen.add(key)
            terms.setdefault(key, []).append(weight / (k + rank))

    try:
        scores = {key: fsum(parts) for key, parts in terms.items()}
    except OverflowError as exc:
        raise ValueError("combined score overflow") from exc

    return sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
