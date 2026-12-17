"""Control evidence length using binary decisions over ranked prefixes."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from barnardia.evidence.coverage import _probability

T = TypeVar("T")


@dataclass(frozen=True)
class PrefixDecision:
    """A prefix length, whether it passed, and the scores actually requested."""

    length: int
    sufficient: bool
    observations: tuple[tuple[int, float], ...]


def select_prefix(
    ranked: Sequence[T],
    lengths: Sequence[int],
    score: Callable[[tuple[T, ...]], float],
    *,
    threshold: float,
) -> PrefixDecision:
    """Stop at the first passing prefix or return the last attempted prefix.

    The scorer receives items in ranking order. A failed decision propagates
    to the caller. No assumption is made about monotonicity of the scores.
    """
    sizes = tuple(lengths)
    if not sizes or any(type(n) is not int or not 1 <= n <= len(ranked) for n in sizes):
        raise ValueError("expected prefix lengths within the ranking")
    if any(b <= a for a, b in zip(sizes[:-1], sizes[1:], strict=True)):
        raise ValueError("prefix lengths must increase")
    if not _probability(threshold):
        raise ValueError("expected a probability threshold")

    history = []
    items = tuple(ranked[: sizes[-1]])
    for n in sizes:
        probability = score(items[:n])
        if not _probability(probability):
            raise ValueError("prefix scorer must return a probability")

        history.append((n, float(probability)))
        if probability >= threshold:
            return PrefixDecision(n, True, tuple(history))

    return PrefixDecision(sizes[-1], False, tuple(history))
