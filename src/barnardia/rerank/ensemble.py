"""Combine comparable local relevance logits on the same candidate panel."""

import torch

from .scorers import Scorer, Scores


def mean_scorer(*scorers: Scorer) -> Scorer:
    """Average aligned logits from one or more models, preserving candidate order.

    Use scorers with comparable logit scales. Every scorer receives the same
    texts and runs once per call. Wrap this as the final stage of a cascade
    to restrict the additional work to a fixed shortlist.
    """
    if not scorers or not all(callable(scorer) for scorer in scorers):
        raise ValueError("expected at least one callable scorer")

    @torch.inference_mode()
    def run(query: str, texts: list[str]) -> Scores:
        total = torch.zeros(len(texts), dtype=torch.float64)
        for scorer in scorers:
            result = scorer(query, texts.copy())
            scores = result.get("score")
            if (
                not isinstance(scores, torch.Tensor)
                or scores.shape != total.shape
                or not scores.is_floating_point()
                or not scores.isfinite().all()
            ):
                raise ValueError("expected one finite floating score per candidate")

            total.add_(scores.to(device="cpu", dtype=total.dtype) / len(scorers))

        if not total.isfinite().all():
            raise ValueError("nonfinite ensemble mean")
        return {"score": total}

    return run
