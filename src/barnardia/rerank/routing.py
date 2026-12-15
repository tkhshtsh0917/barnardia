"""Experimental online allocation for a fixed candidate width and two actions."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import torch

from barnardia._rust import PairBudget

from .scorers import Scorer, cascade_scorer


def _features(scores: torch.Tensor, quadratic: bool) -> torch.Tensor:
    if scores.ndim != 2 or len(scores) == 0 or scores.shape[1] < 50:
        raise ValueError("expected rows of at least 50 preliminary scores")
    if not scores.is_floating_point() or not scores.isfinite().all():
        raise ValueError("expected finite floating point scores")

    z = scores.detach().cpu().double().sort(descending=True).values
    gaps = z[:, :1] - z[:, [1, 4, 9, 15, 31, 49]]
    concentration = z.softmax(1).square().sum(1)
    columns = [z[:, 0], gaps, z.mean(1), z.std(1, correction=0), concentration]
    if quadratic:
        columns.extend([gaps.square(), gaps.diff(dim=1)])

    features = torch.column_stack(columns)
    if not features.isfinite().all():
        raise ValueError("nonfinite routing features")
    return features


@dataclass(frozen=True)
class GainModel:
    """Predict the utility difference between a fixed shortlist and skipping it."""

    width: int
    quadratic: bool
    center: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor
    intercept: float

    @classmethod
    def fit(cls, scores: torch.Tensor, gains: torch.Tensor, *, quadratic: bool = False) -> "GainModel":
        """Fit from preliminary logits and paired, per-query utility differences."""
        features = _features(scores, quadratic)
        if gains.shape != (len(features),) or not gains.is_floating_point() or not gains.isfinite().all():
            raise ValueError("expected one finite floating point gain per query")

        target = gains.detach().cpu().double()
        center = features.mean(0)
        scale = features.std(0, correction=0).clamp_min(1e-8)
        x = (features - center) / scale
        gram = x.T @ x + 10 * torch.eye(x.shape[1], dtype=x.dtype)
        weights = torch.linalg.solve(gram, x.T @ (target - target.mean()))
        if not weights.isfinite().all():
            raise ValueError("unstable gain fit")

        return cls(scores.shape[1], quadratic, center, scale, weights, float(target.mean()))

    def __call__(self, scores: torch.Tensor) -> float:
        if scores.shape != (self.width,):
            raise ValueError("candidate width differs from training")

        features = _features(scores[None], self.quadratic)
        return float(((features - self.center) / self.scale @ self.weights).item() + self.intercept)


@dataclass(frozen=True)
class Route:
    """Ranking and the reservation made for this request."""

    scores: torch.Tensor
    predicted_gain: float
    pairs: int
    credit: int


class RoutedCascade:
    """Use one instance per ordered stream. Supply the same shortlist used to label gains."""

    def __init__(
        self,
        first: Scorer,
        final: Scorer,
        predict: Callable[[torch.Tensor], float],
        *,
        allowance: int,
        shortlist: int,
        threshold: float = 0.0,
    ) -> None:
        if type(allowance) is not int or not 0 <= allowance < 2**64:
            raise ValueError("expected a nonnegative 64-bit pair allowance")
        if type(shortlist) is not int or shortlist < 1:
            raise ValueError("expected a positive shortlist")
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("expected a finite nonnegative threshold")

        self._budget = PairBudget(allowance)
        self._first = first
        self._final = final
        self._predict = predict
        self._threshold = threshold
        self._shortlist = shortlist

    def rank(self, query: str, texts: list[str]) -> Route:
        """Score once, then reserve the full final call before invoking the model."""
        if len(texts) < self._shortlist:
            raise ValueError("candidate count below shortlist")
        prior = self._first(query, texts)["score"]
        if prior.shape != (len(texts),) or not prior.isfinite().all():
            raise ValueError("expected one finite preliminary score per candidate")

        gain = self._predict(prior.clone())
        if not isfinite(gain):
            raise ValueError("expected a finite predicted gain")

        requested = gain > 0 and gain >= self._threshold
        if not self._budget.admit(requested, self._shortlist):
            return Route(prior, gain, 0, self._budget.credit)

        def checked_final(q: str, docs: list[str]) -> dict[str, torch.Tensor]:
            refined = self._final(q, docs)["score"]
            if refined.shape != (len(docs),) or not refined.isfinite().all():
                raise ValueError("expected one finite final score per finalist")
            return {"score": refined.cpu()}

        scorer = cascade_scorer(lambda q, docs: {"score": prior}, checked_final, self._shortlist)
        scores = scorer(query, texts)["score"]
        return Route(scores, gain, self._shortlist, self._budget.credit)
