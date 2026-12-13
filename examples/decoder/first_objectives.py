"""Binary listwise and tie-aware setwise losses on one window of decoder logits."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import mlx.core as mx


@lru_cache(maxsize=64)
def subsets(width: int, size: int) -> mx.array:
    """Enumerate the small, fixed-size candidate sets in the current window."""
    if not 1 <= size < width <= 10:
        raise ValueError("set size must be positive and smaller than the window, with at most ten candidates")
    return mx.array(list(combinations(range(width), size)))


def listwise(logits: mx.array, labels: mx.array) -> mx.array:
    """Optimize mass assigned to the equally weighted relevant documents."""
    return mx.logsumexp(logits) - (logits * labels).sum() / labels.sum()


def setwise(logits: mx.array, labels: mx.array, size: int) -> mx.array:
    """Optimize summed probability of all subsets attaining the largest gain."""
    indices = subsets(logits.shape[0], size)
    scores = logits[indices].sum(axis=-1)
    gains = labels[indices].sum(axis=-1)
    optimal = mx.where(gains == gains.max(), scores, -mx.inf)
    return mx.logsumexp(scores) - mx.logsumexp(optimal)
