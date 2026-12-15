"""Compare local strategies against a fixed fallback using paired observations."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .routing import _features


def _targets(utilities: Mapping[str, torch.Tensor], fallback: str) -> tuple[tuple[str, ...], torch.Tensor]:
    if fallback not in utilities or len(utilities) < 2:
        raise ValueError("expected a fallback and at least one alternative")

    names = (fallback, *(name for name in utilities if name != fallback))
    values = []
    for name in names:
        u = utilities[name]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("expected nonempty strategy names")
        if u.ndim != 1 or len(u) < 2 or u.shape != utilities[fallback].shape:
            raise ValueError("expected aligned query vectors with at least two observations")
        if not u.is_floating_point() or not u.isfinite().all():
            raise ValueError("expected finite floating point utilities")
        values.append(u.detach().cpu().double())

    y = torch.column_stack(values)
    delta = y - y[:, :1]
    if not delta.isfinite().all():
        raise ValueError("expected finite paired differences")
    return names, delta


def domain_choice(utilities: Mapping[str, torch.Tensor], *, fallback: str) -> str:
    """Pick the highest average utility on calibration queries, preferring fallback ties."""
    names, delta = _targets(utilities, fallback)
    return names[int(delta.mean(0).argmax())]


def _coefficients(features: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    center = features.mean(0)
    scale = features.std(0, correction=0).clamp_min(1e-8)
    x = (features - center) / scale
    target = delta.mean(0)
    gram = x.T @ x + 10 * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    slopes = torch.linalg.solve(gram, x.T @ (delta - target)) / scale[:, None]
    return torch.vstack((slopes, target - center @ slopes))


@dataclass(frozen=True)
class CalibratedPolicy:
    """Query-level strategy choice from group-resampled gain estimates."""

    names: tuple[str, ...]
    width: int
    coefficients: torch.Tensor

    @classmethod
    def fit(
        cls,
        scores: torch.Tensor,
        utilities: Mapping[str, torch.Tensor],
        groups: torch.Tensor,
        *,
        fallback: str,
        seed: int = 42,
    ) -> "CalibratedPolicy":
        """Fit 256 ridge models, resampling whole articles or other query groups."""
        names, delta = _targets(utilities, fallback)
        x = _features(scores, False)
        if len(x) != len(delta) or groups.shape != (len(x),) or groups.dtype != torch.long:
            raise ValueError("expected aligned scores and one int64 group per query")

        members = [torch.where(groups.cpu() == g)[0] for g in groups.cpu().unique()]
        if len(members) < 2:
            raise ValueError("expected at least two distinct groups")

        rng = torch.Generator().manual_seed(seed)
        draws = torch.randint(len(members), (256, len(members)), generator=rng, device=x.device)
        fits = []
        for draw in draws.tolist():
            rows = torch.cat([members[i] for i in draw])
            fits.append(_coefficients(x[rows], delta[rows]))

        weights = torch.stack(fits)
        if not weights.isfinite().all():
            raise ValueError("nonfinite calibration coefficients")
        return cls(names, scores.shape[1], weights)

    def choose(self, scores: torch.Tensor) -> str:
        """Prefer the fallback unless an alternative's fifth percentile gain is positive."""
        if scores.shape != (self.width,):
            raise ValueError("candidate width differs from calibration")
        x = _features(scores[None], False)
        draws = (x @ self.coefficients[:, :-1]).squeeze(1) + self.coefficients[:, -1]
        if not draws.isfinite().all():
            raise ValueError("nonfinite predicted differences")

        lower = torch.quantile(draws, 0.05, dim=0)
        return self.names[int(lower.argmax())]
