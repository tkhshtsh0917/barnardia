"""Distill an answer teacher and a relative ranking teacher into one linear head."""

import torch

from .sufficiency import AnswerSufficiency, distill_sufficiency


def panel_targets(
    probabilities: torch.Tensor, logits: torch.Tensor, *, ranking_weight: float
) -> torch.Tensor:
    """Blend aligned binary probabilities with within-panel relative preferences.

    Each row is one full query panel. Constant ranking scores give a neutral
    preference of 0.5. A mixed target is not a calibrated sufficiency label.
    """
    if type(ranking_weight) not in (int, float) or not 0 <= ranking_weight <= 1:
        raise ValueError("expected a ranking weight in [0, 1]")
    if not isinstance(logits, torch.Tensor) or not isinstance(probabilities, torch.Tensor):
        raise ValueError("expected tensor teacher panels")
    if logits.ndim != 2 or logits.shape != probabilities.shape or not len(logits) or logits.size(1) < 2:
        raise ValueError("expected aligned panels of at least two candidates")
    for values in (logits, probabilities):
        if not values.is_floating_point() or not values.isfinite().all():
            raise ValueError("expected finite floating teacher values")
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("expected teacher probabilities in [0, 1]")

    relative = _relative_preferences(logits.detach().cpu().double())
    return torch.lerp(probabilities.detach().cpu().double(), relative, ranking_weight)


def _relative_preferences(scores: torch.Tensor) -> torch.Tensor:
    # A rounded mean can give a constant decimal row a nonzero deviation.
    constant = scores.amin(dim=1, keepdim=True) == scores.amax(dim=1, keepdim=True)
    scores = scores.masked_fill(constant, 0)

    scale = scores.abs().amax(dim=1, keepdim=True)
    scores = scores / scale.masked_fill(scale == 0, 1)

    # Remove the common offset before averaging nearly identical logits.
    scores = scores - scores[:, :1]
    centered = scores - scores.mean(dim=1, keepdim=True)
    spread = scores.std(dim=1, correction=0, keepdim=True)
    return (centered / spread.masked_fill(spread == 0, 1)).sigmoid()


def distill_panel_teachers(
    features: torch.Tensor,
    probabilities: torch.Tensor,
    logits: torch.Tensor,
    *,
    ranking_weight: float,
) -> AnswerSufficiency:
    """Fit a ranking head to two teachers on the same frozen candidate panels.

    Supply classifier inputs shaped (queries, candidates, features) and two
    matching score matrices in the same query and document order. No padding
    is supported. Export the head for ranking, not for deciding when to stop.
    """
    targets = panel_targets(probabilities, logits, ranking_weight=ranking_weight)
    if not isinstance(features, torch.Tensor) or features.ndim != 3 or features.shape[:2] != targets.shape:
        raise ValueError("expected one feature vector per panel entry")

    return distill_sufficiency(features.flatten(0, 1), targets.flatten())
