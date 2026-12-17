"""Predict whether a proposed extract answers its question completely."""

import torch
from torch import nn


def _features(x: torch.Tensor, width: int | None = None) -> None:
    if (
        x.ndim != 2
        or not x.numel()
        or (width is not None and x.shape[1] != width)
        or not x.is_floating_point()
    ):
        raise ValueError("expected a nonempty floating feature matrix")
    if not x.isfinite().all():
        raise ValueError("nonfinite features")


class AnswerSufficiency(nn.Module):
    """Estimate a probability for each proposed extract using a fitted logistic model.

    Use training rows from a frozen or out-of-fold extractor. Include evidence
    and boundary features available at inference. Keep the feature order and
    extractor version with the state dictionary.
    """

    def __init__(self, width: int):
        super().__init__()
        if type(width) is not int or width <= 0:
            raise ValueError("expected a positive feature count")

        self.register_buffer("mean", torch.zeros(width, dtype=torch.float64))
        self.register_buffer("scale", torch.ones_like(self.mean))
        self.register_buffer("weight", torch.zeros(width + 1, dtype=torch.float64))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one probability per row, on the model device."""
        _features(features, self.mean.numel())
        x = (features.to(self.mean) - self.mean) / self.scale
        logits = x @ self.weight[:-1] + self.weight[-1]
        if not logits.isfinite().all():
            raise ValueError("nonfinite answer logits")
        return logits.sigmoid()


def fit_sufficiency(features: torch.Tensor, correct: torch.Tensor) -> AnswerSufficiency:
    """Fit on CPU using boolean labels for complete, supported answers.

    The intercept is unpenalized. Both classes are required. Exclude unjudged
    examples instead of training on them as negatives.
    """
    _features(features)
    if correct.shape != (len(features),) or correct.dtype != torch.bool:
        raise ValueError("expected aligned boolean labels")
    if not correct.any() or correct.all():
        raise ValueError("expected both correct and incorrect extracts")

    return _fit(features, correct)


def distill_sufficiency(features: torch.Tensor, probabilities: torch.Tensor) -> AnswerSufficiency:
    """Fit a CPU logistic head from aligned binary teacher probabilities.

    Supply one probability per feature row for the same evidence. Absolute
    scores retain the teacher's scale. Calibrate stopping separately.
    """
    _features(features)
    if probabilities.shape != (len(features),) or not probabilities.is_floating_point():
        raise ValueError("expected aligned floating probabilities")
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("expected finite probabilities in [0, 1]")
    if (probabilities == 0).all() or (probabilities == 1).all():
        raise ValueError("expected positive target mass for both outcomes")

    return _fit(features, probabilities)


def _fit(features: torch.Tensor, correct: torch.Tensor) -> AnswerSufficiency:
    with torch.device("cpu"):
        model = AnswerSufficiency(features.shape[1])

    x = features.detach().to(model.mean)
    # BCE saves targets for backward, which requires a regular tensor even on CPU.
    target = correct.detach().to(model.mean, copy=True)

    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0, correction=0).clamp_min(1e-8))
    x = (x - model.mean) / model.scale

    weights = nn.Parameter(model.weight.clone())
    optimizer = torch.optim.LBFGS([weights], max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = x @ weights[:-1] + weights[-1]
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="sum")
        loss = loss + weights[:-1].square().sum() / 2
        if not loss.isfinite():
            raise ValueError("nonfinite sufficiency loss")
        loss.backward()
        return loss

    optimizer.step(closure)
    model.weight.copy_(weights.detach())
    return model
