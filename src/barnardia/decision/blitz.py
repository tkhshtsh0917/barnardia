"""Budgeted probability windows for the Rust Blitz scheduler."""

from collections.abc import Callable, Sequence

from barnardia._rust import scored_blitz as _scored_blitz
from barnardia.evidence.coverage import _probability


def scored_blitz(
    size: int,
    score: Callable[[tuple[int, ...]], Sequence[float]],
    *,
    window_size: int,
    top_k: int,
    margin: float,
    max_calls: int,
) -> list[int]:
    """Return ranked zero-based offsets using one probability per requested offset.

    Use a nonnegative margin or positive infinity for the original cycle policy.
    Raises RuntimeError on budget exhaustion or an unresolved schedule.
    """
    if any(type(value) is not int or value < 0 for value in (size, window_size, top_k, max_calls)):
        raise ValueError("expected nonnegative integer sizes and call budget")
    if type(margin) not in (float, int) or not margin >= 0:
        raise ValueError("expected a nonnegative cycle margin")

    def observe(indices: list[int]) -> list[float]:
        values = list(score(tuple(indices)))
        if len(values) != len(indices) or not all(map(_probability, values)):
            raise ValueError("expected one probability per candidate")
        return values

    return _scored_blitz(size, window_size, top_k, margin, max_calls, observe)
