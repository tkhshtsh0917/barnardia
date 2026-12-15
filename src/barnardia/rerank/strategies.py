"""Allocate a sequential stream's final-stage pairs across competing scorers."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite

import torch

from barnardia._rust import PairBudget

from .scorers import Scorer, cascade_scorer


@dataclass(frozen=True)
class Strategy:
    """One finalist model and schedule, with gain relative to skipping refinement."""

    name: str
    final: Scorer
    shortlist: int
    predict: Callable[[torch.Tensor], float]
    first_weight: float = 0.0
    threshold: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("expected a strategy name")
        if not callable(self.final) or not callable(self.predict):
            raise ValueError("expected a scorer and gain predictor")
        if type(self.shortlist) is not int or not 0 < self.shortlist < 2**64:
            raise ValueError("expected a positive 64-bit shortlist")
        if type(self.first_weight) not in (int, float) or not 0 <= self.first_weight < 1:
            raise ValueError("first weight must be in [0, 1)")
        if not isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("expected a finite nonnegative threshold")


@dataclass(frozen=True)
class Decision:
    """A None strategy indicates that the preliminary scores were retained."""

    scores: torch.Tensor
    strategy: str | None
    predictions: dict[str, float]
    pairs: int
    credit: int


def _refine(option: Strategy, query: str, texts: list[str], prior: torch.Tensor) -> torch.Tensor:
    def checked_final(q: str, docs: list[str]) -> dict[str, torch.Tensor]:
        refined = option.final(q, docs)["score"]
        if refined.shape != (len(docs),) or not refined.isfinite().all():
            raise ValueError("expected one finite final score per finalist")
        return {"score": refined.cpu()}

    scorer = cascade_scorer(
        lambda q, docs: {"score": prior}, checked_final, option.shortlist, first_weight=option.first_weight
    )
    return scorer(query, texts)["score"]


class StrategyRouter:
    """Choose the largest positive affordable gain. Use one router per sequential stream."""

    def __init__(self, first: Scorer, strategies: Sequence[Strategy], *, allowance: int, max_pairs: int):
        if any(type(v) is not int or not 0 <= v < 2**64 for v in (allowance, max_pairs)):
            raise ValueError("expected nonnegative 64-bit pair limits")

        options = tuple(strategies)
        if not options or len({s.name for s in options}) != len(options):
            raise ValueError("expected strategies with unique names")

        self._first = first
        self._options = options
        self._allowance = allowance
        self._limit = max_pairs
        self._budget = PairBudget(allowance)

    def rank(self, query: str, texts: list[str]) -> Decision:
        """Validate before accrual. Charge a final call even if its scorer fails."""
        if not texts or any(s.shortlist > len(texts) for s in self._options):
            raise ValueError("candidate count below shortlist")
        if any(s.first_weight and s.shortlist == len(texts) for s in self._options):
            raise ValueError("fusion requires a proper shortlist")

        prior = self._first(query, texts)["score"]
        if prior.shape != (len(texts),) or not prior.isfinite().all():
            raise ValueError("expected one finite preliminary score per candidate")

        predictions = {s.name: float(s.predict(prior.clone())) for s in self._options}
        if not all(map(isfinite, predictions.values())):
            raise ValueError("expected a finite predicted gain")

        available = min(self._limit, self._budget.credit + self._allowance)
        eligible = (
            s
            for s in self._options
            if s.shortlist <= available and predictions[s.name] > 0 and predictions[s.name] >= s.threshold
        )
        choice = max(eligible, key=lambda s: (predictions[s.name], -s.shortlist), default=None)

        if choice is None:
            self._budget.admit(False, 1)
            return Decision(prior, None, predictions, 0, self._budget.credit)

        if not self._budget.admit(True, choice.shortlist):
            raise RuntimeError("concurrent use of a sequential router")
        scores = _refine(choice, query, texts, prior)
        return Decision(scores, choice.name, predictions, choice.shortlist, self._budget.credit)
