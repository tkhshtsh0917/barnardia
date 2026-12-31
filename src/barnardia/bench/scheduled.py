"""Measure complete requests, including the Rust schedule and model calls."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

from barnardia import ndcg_at_k
from barnardia.rerank.backend import (
    LocalBackend,
    add_backend_options,
    endpoint,
    schedule_options,
    validate_cross_options,
)
from barnardia.rerank.limits import endpoint_limits, request_limits
from barnardia.train.features.panels import load_panel

from . import latency_ms
from .artifacts import cross_pairs


def main(argv):
    parser = argparse.ArgumentParser(prog="barnardia bench", description=__doc__)
    parser.add_argument("--kind", required=True, choices=("endpoint", "local"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("panels", nargs="+", type=Path)
    add_backend_options(parser)
    args = parser.parse_args(argv)
    validate_cross_options(parser, args)
    limits = endpoint_limits(parser, args)
    if (args.kind == "local") != bool(args.head or args.cross_encoder) or (args.encoder and not args.head):
        parser.error("local mode requires --head or --cross-encoder; --encoder requires --head")
    if args.kind == "local" and args.base_url:
        parser.error("--base-url requires endpoint mode")

    options = {} if args.cross_encoder else schedule_options(args)
    if args.cross_encoder:
        from barnardia.rerank.local_cross import load_cross_encoder
        from barnardia.train.encoders.embedding.snapshot import snapshot_digest

        run = load_cross_encoder(args)
        snapshots = {"model_sha256": snapshot_digest(args.cross_encoder)}
        if args.set_head:
            snapshots["set_head_sha256"] = sha256(args.set_head.read_bytes()).hexdigest()
        if args.final_model:
            if args.boundary is not None:
                snapshots["boundary"] = vars(args.boundary)
            snapshots["first_weight"] = args.first_weight
            snapshots["retrieval_weight"] = args.retrieval_weight
            snapshots["final_model_sha256"] = snapshot_digest(args.final_model)
    elif args.head:
        run = LocalBackend(args.head, args.encoder)
    else:
        client = endpoint(args.base_url, args.model, limits.get("max_inflight"))

        def run(request):
            return client.rerank({**request, **request_limits(limits)})

    args.output.mkdir(parents=True, exist_ok=True)
    for panel in args.panels:
        dest = args.output / f"{panel.stem}.json"
        if dest.exists():
            parser.error(f"output exists: {dest}")
        queries, digest = load_panel(panel)
        if args.cross_encoder:
            for query in queries[:5]:
                run(ranking_request(query, options))

        rows = []
        for query in queries:
            request = ranking_request(query, options)
            start = time.perf_counter()
            if args.cross_encoder and args.schedule:
                execution = run.record(request)
                response = execution["result"]
            else:
                response = run(request)
            seconds = time.perf_counter() - start
            result = response if args.kind == "local" else response["result"]
            qrels = [(doc["id"], float(doc["gain"] or 0)) for doc in query["candidates"]]
            row = {
                "id": query["id"],
                "seconds": seconds,
                "result": result,
                "ndcg_at_10": ndcg_at_k(result["ids"], qrels, 10),
            }
            if limits:
                calls = response["calls"]
                row["recorded_windows"] = len(calls)
                row["http_attempts"] = sum(len(call["attempts"]) for call in calls)
            if args.kind == "endpoint" and response.get("usage_summary", {}).get("available"):
                row["usage_summary"] = response["usage_summary"]
            if args.cross_encoder and args.schedule:
                row["scored_pairs"] = sum(len(call["ids"]) for call in execution["trace"]["calls"])
            elif args.cross_encoder:
                row["scored_pairs"] = cross_pairs(len(query["candidates"]), args.shortlist)
            rows.append(row)

        scores = [row["ndcg_at_10"] for row in rows if row["ndcg_at_10"] is not None]
        summary = {
            "queries": len(rows),
            "evaluated_queries": len(scores),
            "ndcg_at_10": sum(scores) / len(scores) if scores else None,
            "complete_queries": sum(row["result"]["complete"] for row in rows),
            "latency_ms": latency_ms(rows),
        }
        report = {
            "panel_sha256": digest,
            "schedule": run.options if args.cross_encoder and args.schedule else options,
            "kind": args.kind,
            "timing_scope": "ranking_request",
            "rows": rows,
            "summary": summary,
        }
        if limits:
            report["endpoint_limits"] = limits
        if args.cross_encoder:
            report.update(
                cross_encoder=args.cross_encoder.name,
                final_model=args.final_model.name if args.final_model else None,
                shortlist=args.shortlist,
                device=args.device or "cpu",
                warmup_queries=min(5, len(queries)),
                **snapshots,
            )

        with dest.open("x") as stream:
            json.dump(report, stream, allow_nan=False)
        print(json.dumps(summary))


def ranking_request(query, options):
    candidates = [{"id": doc["id"], "text": doc["text"]} for doc in query["candidates"]]
    return {**options, "query": query["query"], "candidates": candidates, "top_k": min(10, len(candidates))}
