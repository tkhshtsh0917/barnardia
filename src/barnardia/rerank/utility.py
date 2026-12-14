"""Choose two finalists using the joint value of their evidence."""

from __future__ import annotations

from fractions import Fraction
from math import isfinite

import torch

from barnardia.train.set_utility import EvidenceSetValue


@torch.inference_mode()
def select_evidence_pair(
    model: EvidenceSetValue,
    features: torch.Tensor,
    *,
    prior_scores: torch.Tensor | None = None,
    max_prior_drop: float | None = None,
) -> tuple[int, int]:
    """Return zero-based indices of the highest-value pair, in input order.

    Args:
        model: A trained utility head on the same device as the features.
        features: A [documents, features] matrix in the training feature schema.
        prior_scores: Optional baseline logits [documents]. Supply only when
            the head was trained to predict a residual on their sum.
        max_prior_drop: Optional nonnegative tolerance in summed prior
            units. Only pairs within this distance of the best prior
            sum can win. Requires prior_scores. Zero permits ties.

    Returns:
        Two input positions. Exact ties favor the lexicographically first
        pair. Original scores and the order of other documents are unaffected.

    Raises:
        ValueError: If the panel is outside the supported range or malformed.
    """
    if features.ndim != 2 or not 2 <= features.size(0) <= 16:
        raise ValueError("expected a panel of 2 to 16 documents")

    if max_prior_drop is not None:
        if prior_scores is None:
            raise ValueError("a drop limit requires prior scores")
        if type(max_prior_drop) not in (int, float) or not isfinite(max_prior_drop) or max_prior_drop < 0:
            raise ValueError("expected a finite nonnegative prior drop limit")

    count = features.size(0)
    pairs = torch.triu_indices(count, count, offset=1, device=features.device).T
    masks = torch.zeros((len(pairs), count), dtype=torch.bool, device=features.device)
    masks.scatter_(1, pairs, True)

    values, _ = model(features.unsqueeze(0), masks)
    scores = values[0]
    if prior_scores is not None:
        if prior_scores.shape != (count,) or not prior_scores.is_floating_point():
            raise ValueError("expected one floating point prior per document")
        prior = prior_scores.to(scores)[pairs].sum(dim=1)
        scores = scores + prior
        if not scores.isfinite().all():
            raise ValueError("nonfinite combined utility")

        if max_prior_drop is not None:
            scores = scores.masked_fill(prior.max() - prior > max_prior_drop, -torch.inf)

    left, right = pairs[scores.argmax()].tolist()
    return left, right


def order_evidence_pair(affinity: torch.Tensor) -> tuple[int, int]:
    """Match two selected passages to two questions in presentation order.

    Supply a finite floating-point matrix [questions, passages] of shape
    [2, 2]. Each entry measures support for one question, for example
    lexical coverage or a cross-encoder score. Returns the permutation
    maximizing total affinity, preserving input order on ties.

    This only orders the supplied pair. It does not certify that either
    question is answerable or that different passages are required.
    """
    if affinity.shape != (2, 2) or not affinity.is_floating_point() or not affinity.isfinite().all():
        raise ValueError("expected a finite 2 by 2 affinity matrix")

    (first, second), (third, fourth) = affinity.tolist()
    swapped, original = second + third, first + fourth
    if swapped == original:
        # Double precision can hide small advantages or overflow both totals.
        swapped = Fraction(second) + Fraction(third)
        original = Fraction(first) + Fraction(fourth)
    return (1, 0) if swapped > original else (0, 1)
