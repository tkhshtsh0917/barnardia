"""Choose two finalists using the joint value of their evidence."""

from __future__ import annotations

from fractions import Fraction
from math import isfinite

import torch

from barnardia.train.set_utility import EvidenceSetValue


def _score_pairs(model: EvidenceSetValue, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if features.ndim != 2 or not 2 <= features.size(0) <= 16:
        raise ValueError("expected a panel of 2 to 16 documents")

    count = features.size(0)
    pairs = torch.triu_indices(count, count, offset=1, device=features.device).T
    masks = torch.zeros((len(pairs), count), dtype=torch.bool, device=features.device)
    masks.scatter_(1, pairs, True)

    values, _ = model(features.unsqueeze(0), masks)
    return pairs, values[0]


def _pair_priors(prior: torch.Tensor, pairs: torch.Tensor, scores: torch.Tensor, count: int) -> torch.Tensor:
    if prior.shape != (count,) or not prior.is_floating_point():
        raise ValueError("expected one floating point prior per document")
    return prior.to(scores)[pairs].sum(dim=1)


@torch.inference_mode()
def evidence_pair_options(
    model: EvidenceSetValue,
    features: torch.Tensor,
    *,
    prior_scores: torch.Tensor,
    strengths: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
) -> tuple[tuple[int, int], ...]:
    """Keep the baseline pair and one winner per residual strength.

    Position zero always contains the two highest individual priors.
    Each following pair maximizes the prior sum plus the corresponding
    fraction of the learned correction. Repeated winners preserve the
    mapping to strengths. Deduplicate before calling a reader.
    """
    if any(type(s) not in (float, int) or not 0 < s <= 1 for s in strengths):
        raise ValueError("expected correction strengths in (0, 1]")

    pairs, residual = _score_pairs(model, features)
    prior = _pair_priors(prior_scores, pairs, residual, features.size(0))
    factors = prior.new_tensor(strengths).unsqueeze(1)
    scores = prior + factors * residual
    if not prior.isfinite().all() or not scores.isfinite().all():
        raise ValueError("nonfinite pair utility")

    baseline = prior_scores.argsort(descending=True, stable=True)[:2].sort().values
    best = pairs[scores.argmax(dim=1)].tolist()
    return (tuple(baseline.tolist()), *(tuple(pair) for pair in best))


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
    if max_prior_drop is not None:
        if prior_scores is None:
            raise ValueError("a drop limit requires prior scores")
        if type(max_prior_drop) not in (int, float) or not isfinite(max_prior_drop) or max_prior_drop < 0:
            raise ValueError("expected a finite nonnegative prior drop limit")

    pairs, scores = _score_pairs(model, features)
    if prior_scores is not None:
        prior = _pair_priors(prior_scores, pairs, scores, features.size(0))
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
