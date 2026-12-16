"""Fit a retrieval prior to judged candidates near a cascade cutoff."""

import argparse
import json
import math
from pathlib import Path

from barnardia.rerank.retrieval import shortlist_order, validate_weight
from barnardia.train.features.panels import load_panel


def fit(rows: list[dict], protected: int, depth: int, prior: float) -> tuple[float, int]:
    """Minimize average listwise cross entropy over informative windows."""
    validate_weight(prior)
    if not 0 <= protected < depth - 1:
        raise ValueError("leave at least two positions for boundary selection")

    losses = [0.0] * 101
    used = 0
    for row in rows:
        docs = row["candidates"]
        scores = [doc["score"] for doc in docs]
        if not all(type(s) in (int, float) and math.isfinite(s) for s in scores):
            raise ValueError("each candidate needs a finite score")

        order = shortlist_order(scores, prior)[protected:depth]
        judged = [i for i in order if docs[i]["gain"] is not None]
        positives = [i for i in judged if docs[i]["gain"] == 1]
        if not positives or len(positives) == len(judged):
            continue

        used += 1
        for j in range(len(losses)):
            logits = {i: scores[i] - (j / 100) * math.log2(i + 1) for i in judged}
            peak = max(logits.values())
            log_sum = math.log(sum(math.exp(v - peak) for v in logits.values()))
            losses[j] += log_sum + sum(peak - logits[i] for i in positives) / len(positives)

    if not used or not all(map(math.isfinite, losses)):
        raise ValueError("need finite losses and at least one boundary with both classes")

    return min(range(len(losses)), key=losses.__getitem__) / 100, used


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--protected", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--retrieval-weight", type=float, default=0.0)
    args = parser.parse_args()

    try:
        rows, digest = load_panel(args.source)
        weight, used = fit(rows, args.protected, args.depth, args.retrieval_weight)
    except (KeyError, ValueError, OverflowError, TypeError, OSError) as error:
        parser.error(str(error))

    print(json.dumps({"weight": weight, "informative_queries": used, "panel_sha256": digest}))


if __name__ == "__main__":
    main()
