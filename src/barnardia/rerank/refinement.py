"""Spend a second scoring pass only on close decisions."""

from collections.abc import Mapping
from functools import cmp_to_key
from math import isfinite

import torch

from .cross_encoder import tie_identical_texts
from .scorers import Scorer, Scores, _validate_panel


def _values(scorer: Scorer, query: str, texts: list[str]) -> torch.Tensor:
    result = scorer(query, list(texts))
    values = result.get("score") if isinstance(result, Mapping) else None
    if (
        not isinstance(values, torch.Tensor)
        or not values.is_floating_point()
        or values.shape != (len(texts),)
        or not values.isfinite().all()
    ):
        raise ValueError("expected one finite floating score per candidate")

    return tie_identical_texts(texts, values.detach().cpu().double())


def _integer_scores(scores: torch.Tensor) -> tuple[list[int], int]:
    """Rescale binary floats to integers without changing their z-scores."""
    ratios = [value.as_integer_ratio() for value in scores.tolist()]
    # All denominators are powers of two.
    scale = max(denominator for _, denominator in ratios)
    values = [n * (scale // d) for n, d in ratios]
    variance = len(values) * sum(x * x for x in values) - sum(values) ** 2
    # Constant rows have zero pairwise differences with any positive divisor.
    return values, variance or 1


def _blended_order(primary: torch.Tensor, secondary: torch.Tensor, weight: float) -> list[int]:
    """Compare weighted z-scores exactly, keeping primary order on ties."""
    first, first_variance = _integer_scores(primary)
    second, second_variance = _integer_scores(secondary)
    numerator, denominator = weight.as_integer_ratio()

    def compare(i: int, j: int) -> int:
        # Subtracting two scores cancels the mean. If the two differences
        # oppose each other, compare their squared magnitudes without sqrt.
        a = (denominator - numerator) * (first[j] - first[i])
        b = numerator * (second[j] - second[i])
        return a * abs(a) * second_variance + b * abs(b) * first_variance

    return sorted(range(len(first)), key=cmp_to_key(compare))


def refine_scorer(primary: Scorer, secondary: Scorer, *, width: int, max_gap: float, weight: float) -> Scorer:
    """Reorder a prefix when the primary top-two score gap is at most max_gap.

    The secondary scorer receives at most width texts in primary rank order.
    Both score vectors are standardized on that prefix. Return ordinal scores
    for the entire panel, preserving the tail and breaking ties by primary rank.
    Calibrate the gap in the primary model's native units on separate data.
    """
    if type(width) is not int or width < 2:
        raise ValueError("expected a refinement width of at least two")
    if type(max_gap) not in (int, float) or not isfinite(max_gap) or max_gap < 0:
        raise ValueError("expected a finite nonnegative gap")
    if type(weight) not in (int, float) or not 0 < weight <= 1:
        raise ValueError("expected a secondary weight in (0, 1]")

    @torch.inference_mode()
    def run(query: str, texts: list[str]) -> Scores:
        _validate_panel(query, texts)

        prior = _values(primary, query, texts)
        order = prior.argsort(descending=True, stable=True)
        if len(order) >= 2 and (prior[order[0]] - prior[order[1]]).item() <= max_gap:
            prefix = order[:width]
            extra = _values(secondary, query, [texts[i] for i in prefix])
            top = prefix[_blended_order(prior[prefix], extra, weight)]
            order = torch.cat((top, order[width:]))

        ranks = torch.empty_like(prior)
        ranks[order] = torch.arange(len(order), 0, -1, device="cpu", dtype=ranks.dtype)
        return {"score": ranks}

    return run
