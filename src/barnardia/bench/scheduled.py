"""Measure complete requests, including the Rust schedule and model calls."""

import argparse
import json
import time
from pathlib import Path

from barnardia import ndcg_at_k
from barnardia.rerank.backend import (
    LocalBackend,
    add_backend_options,
    endpoint,
    schedule_options,
)
from barnardia.train.features.panels import load_panel

from . import latency_ms


def main(argv):
    parser = argparse.ArgumentParser(prog="barnardia bench", description=__doc__)
    parser.add_argument("--kind", required=True, choices=("endpoint", "local"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("panels", nargs="+", type=Path)
    add_backend_options(parser)
    args = parser.parse_args(argv)
    if (args.kind == "local") != (args.head is not None) or (args.encoder and not args.head):
        parser.error("local mode requires --head and accepts --encoder")
    if args.kind == "local" and args.base_url:
        parser.error("--base-url requires endpoint mode")

    options = schedule_options(args)
    if args.head:
        run = LocalBackend(args.head, args.encoder)
    else:
        client = endpoint(args.base_url, args.model)

        def run(request):
            return client.rerank(request)["result"]

    args.output.mkdir(parents=True, exist_ok=True)
    for panel in args.panels:
        dest = args.output / f"{panel.stem}.json"
        if dest.exists():
            parser.error(f"output exists: {dest}")
        queries, digest = load_panel(panel)
        rows = []
        for query in queries:
            candidates = [{"id": doc["id"], "text": doc["text"]} for doc in query["candidates"]]
            request = {
                **options,
                "query": query["query"],
                "candidates": candidates,
                "top_k": min(10, len(candidates)),
            }
            start = time.perf_counter()
            result = run(request)
            seconds = time.perf_counter() - start
            qrels = [(doc["id"], float(doc["gain"] or 0)) for doc in query["candidates"]]
            rows.append(
                {
                    "id": query["id"],
                    "seconds": seconds,
                    "result": result,
                    "ndcg_at_10": ndcg_at_k(result["ids"], qrels, 10),
                }
            )

        scores = [row["ndcg_at_10"] for row in rows if row["ndcg_at_10"] is not None]
        summary = {
            "queries": len(rows),
            "evaluated_queries": len(scores),
            "ndcg_at_10": sum(scores) / len(scores) if scores else None,
            "complete_queries": sum(row["result"]["complete"] for row in rows),
            "latency_ms": latency_ms(rows),
        }
        with dest.open("x") as stream:
            json.dump(
                {
                    "panel_sha256": digest,
                    "schedule": options,
                    "kind": args.kind,
                    "rows": rows,
                    "summary": summary,
                },
                stream,
                allow_nan=False,
            )
        print(json.dumps(summary))
