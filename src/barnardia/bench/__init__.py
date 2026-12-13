"""Evaluate a local model on a judged panel and measure query latency."""

import argparse
import math
from statistics import fmean, median

from barnardia import ndcg_at_k


def latency_ms(rows):
    elapsed = sorted(row["seconds"] * 1000 for row in rows)
    return {"p50": median(elapsed), "p95": elapsed[math.ceil(0.95 * len(elapsed)) - 1]}


def summarize(panel, result):
    methods = {}
    for method in result["rows"][0]["scores"]:
        scores = []
        for query, row in zip(panel, result["rows"], strict=True):
            documents = query["candidates"]
            # The metric needs opaque string IDs. Positions keep source IDs such as 1 and "1" distinct.
            ids = [str(i) for i in range(len(documents))]
            qrels = [
                (identifier, float(doc["gain"] or 0)) for identifier, doc in zip(ids, documents, strict=True)
            ]
            ranked = sorted(
                zip(ids, row["scores"][method], strict=True), key=lambda pair: pair[1], reverse=True
            )
            score = ndcg_at_k([identifier for identifier, _ in ranked], qrels, 10)
            if score is not None:
                scores.append(score)

        methods[method] = {"ndcg_at_10": fmean(scores) if scores else None, "evaluated_queries": len(scores)}

    return {"queries": len(panel), "latency_ms": latency_ms(result["rows"]), "methods": methods}


def main(argv):
    dispatch = argparse.ArgumentParser(prog="barnardia bench", add_help=False, allow_abbrev=False)
    dispatch.add_argument(
        "--kind",
        choices=("endpoint", "local", "embedding", "cross", "compare"),
        help="Run a benchmark or compare existing reports",
    )
    args, _ = dispatch.parse_known_args(argv)
    if args.kind == "compare":
        from .compare import main as compare

        compare(argv)
        return
    if args.kind in ("endpoint", "local"):
        from .scheduled import main as scheduled

        scheduled(argv)
        return
    if args.kind is None:
        if "--help" in argv or "-h" in argv:
            dispatch.print_help()
            return
        dispatch.error("choose --kind endpoint, local, embedding, cross or compare")

    from barnardia.bench.models import main as benchmark

    benchmark(argv, summarize=summarize)
