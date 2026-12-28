"""Compute paired ranking metrics from validated benchmark artifacts."""

import math
from random import Random
from statistics import fmean

from . import latency_ms
from .artifacts import Artifact, Ranking

NDCG_TOLERANCE = 1e-12


def measure(gains: list[int | None], observed: Ranking, k: int) -> dict:
    top = observed.positions[:k]
    positive = sum(gain == 1 for gain in gains)
    discount = [1 / math.log2(i + 2) for i in range(min(k, len(gains)))]
    ideal = sum(discount[:positive])
    hits = [i for i, position in enumerate(top) if gains[position] == 1]
    score = sum(discount[i] for i in hits) / ideal if ideal else None

    return {
        "ndcg": score,
        "mrr": (1 / (hits[0] + 1) if hits else 0.0) if positive else None,
        "recall": len(hits) / positive if positive else None,
        "hit": bool(hits) if positive else None,
        "judged_fraction": sum(gains[position] is not None for position in top) / len(top) if top else None,
        "known_positives": positive,
        "complete": observed.complete,
        **shortlist_metrics(gains, observed, discount, hits, positive, score),
    }


def shortlist_metrics(
    gains: list[int | None],
    observed: Ranking,
    discount: list[float],
    hits: list[int],
    positive: int,
    score: float | None,
) -> dict:
    selected = observed.shortlist
    if selected is None or not positive:
        return {}

    retained = sum(gains[position] == 1 for position in selected)
    result = {"shortlist_recall": retained / positive}
    top = observed.positions[: len(discount)]
    if len(selected) < len(discount) or not set(top) <= set(selected) or any(g is None for g in gains):
        return result

    ideal = sum(discount[:positive])
    ceiling = sum(discount[:retained]) / ideal
    reordered = sum(discount[: len(hits)]) / ideal

    return {
        **result,
        "ndcg_ceiling": ceiling,
        "shortlist_loss": 1 - ceiling,
        "top_k_membership_loss": max(0, ceiling - reordered),
        "top_k_order_loss": max(0, reordered - score),
    }


def measured(values: list[dict], key: str) -> list:
    return [row[key] for row in values if row.get(key) is not None]


def summary(values: list[dict], artifact: Artifact) -> dict:
    means = {}
    for key in (
        "ndcg",
        "mrr",
        "recall",
        "hit",
        "judged_fraction",
        "shortlist_recall",
        "ndcg_ceiling",
        "shortlist_loss",
        "top_k_membership_loss",
        "top_k_order_loss",
    ):
        defined = measured(values, key)
        means[key] = {"mean": fmean(defined) if defined else None, "queries": len(defined)}

    pairs = [r.scored_pairs for r in artifact.rankings if r.scored_pairs is not None]
    elapsed = [dict(seconds=r.seconds) for r in artifact.rankings if r.seconds is not None]

    return {
        "metrics": means,
        "complete_queries": sum(row["complete"] for row in values),
        "no_known_positive_queries": sum(row["known_positives"] == 0 for row in values),
        "latency_ms": latency_ms(elapsed) if len(elapsed) == len(artifact.rankings) else None,
        "metadata": artifact.metadata,
        "usage": artifact.usage or None,
        "scored_pairs": {"mean": fmean(pairs) if pairs else None, "queries": len(pairs)},
    }


def paired_ndcg(rows: list[dict], samples: int, seed: int) -> dict:
    deltas = [
        row["candidate"]["ndcg"] - row["baseline"]["ndcg"]
        for row in rows
        if row["baseline"]["ndcg"] is not None and row["candidate"]["ndcg"] is not None
    ]
    if not deltas:
        return {"queries": 0, "mean_delta": None, "interval_95": None, "wins": 0, "ties": 0, "losses": 0}

    wins = sum(d > NDCG_TOLERANCE for d in deltas)
    losses = sum(d < -NDCG_TOLERANCE for d in deltas)
    interval = None
    if len(deltas) > 1:
        rng = Random(seed)
        draws = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(samples))
        interval = [draws[math.ceil(p * samples) - 1] for p in (0.025, 0.975)]

    return {
        "queries": len(deltas),
        "mean_delta": fmean(deltas),
        "interval_95": interval,
        "wins": wins,
        "ties": len(deltas) - wins - losses,
        "losses": losses,
    }


def compare(
    panel: list[dict], baseline: Artifact, candidate: Artifact, k: int, samples: int, seed: int
) -> dict:
    rows = []
    for query, before, after in zip(panel, baseline.rankings, candidate.rankings, strict=True):
        gains = [doc["gain"] for doc in query["candidates"]]
        rows.append(
            {"id": query["id"], "baseline": measure(gains, before, k), "candidate": measure(gains, after, k)}
        )

    return {
        "cutoff": k,
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
        "baseline": summary([row["baseline"] for row in rows], baseline),
        "candidate": summary([row["candidate"] for row in rows], candidate),
        "paired_ndcg": paired_ndcg(rows, samples, seed),
        "rows": rows,
    }
