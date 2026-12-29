"""Compare several saved runs against the first one without calling a model."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from barnardia.bench.artifacts import Artifact, read_artifact
from barnardia.bench.comparison_metrics import NDCG_TOLERANCE, compare
from barnardia.bench.report_output import write_json_stdout
from barnardia.train.features.panels import load_panel, unique_fields


def read_runs(path: Path) -> list[dict]:
    """Resolve report paths relative to the run list."""
    runs = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("list a baseline followed by at least one candidate")

    names = set()
    for run in runs:
        if not isinstance(run, dict) or run.keys() - {"name", "report", "method", "first"}:
            raise ValueError("expected name, report and optional method or first")

        name = run.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in names:
            raise ValueError("use unique run names containing letters, digits, dots, dashes or underscores")
        names.add(name)

        if "report" not in run or any(
            not isinstance(v, str) or (k != "method" and not v.strip()) for k, v in run.items()
        ):
            raise ValueError("expected nonempty paths and a string score field")
        for key in ("report", "first"):
            if key in run:
                run[key] = path.parent / run[key]

    return runs


def summarize_run(run: dict, artifact: Artifact, summary: dict, changes: dict | None) -> dict:
    """Keep the denominators and only include metadata needed to interpret the run."""
    metadata = summary.pop("metadata")
    failures = Counter(row.failure_reason for row in artifact.rankings if not row.complete)
    keys = (
        "report_sha256",
        "kind",
        "model",
        "revision",
        "preprocessing",
        "max_tokens",
        "shortlist",
        "retrieval_weight",
        "score_method",
        "first_stage",
        "shortlist_source",
        "timing_scope",
        "warmup_queries",
        "device",
        "model_sha256",
        "final_model_sha256",
    )

    source = {key: metadata.get(key) for key in keys}
    for key in (
        "model_id",
        "cross_encoder",
        "final_model_id",
        "final_model",
        "set_head_sha256",
        "first_weight",
        "boundary",
    ):
        if key in metadata:
            source[key] = metadata[key]

    if source["model"] is None:
        source["model"] = metadata.get("cross_encoder") or metadata.get("model_id")

    return {
        "name": run["name"],
        "source": source,
        "failures": [{"reason": reason, "count": count} for reason, count in failures.items()],
        **summary,
        "vs_baseline": changes,
    }


def build_table(panel_path: Path, run_path: Path, cutoff: int, samples: int, seed: int) -> dict:
    """Validate each report once and use the same paired estimator as the CLI."""
    panel, digest = load_panel(panel_path)
    runs = read_runs(run_path)

    def read(run):
        return read_artifact(run["report"], panel, digest, cutoff, run.get("method"), run.get("first"))

    baseline = read(runs[0])
    results = []
    for run in runs[1:]:
        candidate = read(run)
        report = compare(panel, baseline, candidate, cutoff, samples, seed)
        if not results:
            results.append(summarize_run(runs[0], baseline, report["baseline"], None))

        changes = report["paired_ndcg"]
        changes["losses_at_least_025"] = sum(
            row["baseline"]["ndcg"] - row["candidate"]["ndcg"] >= 0.25 - NDCG_TOLERANCE
            for row in report["rows"]
            if row["baseline"]["ndcg"] is not None
        )
        results.append(summarize_run(run, candidate, report["candidate"], changes))

    return {
        "panel_sha256": digest,
        "questions": len(panel),
        "cutoff": cutoff,
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
        "runs": results,
    }


def display(value) -> str:
    return "-" if value is None else f"{value:.5f}"


def metric(field: dict) -> str:
    return f"{display(field['mean'])}({field['queries']})"


def lines(table: dict):
    """Print metric means with their own sample sizes, including missing observations."""
    yield f"cutoff={table['cutoff']} questions={table['questions']} baseline={table['runs'][0]['name']}"
    yield (
        "run  complete  nDCG(n)  delta  W/T/L  kept(n)  shortlist_loss(n)"
        "  membership_loss(n)  order_loss(n)  p50_ms  p95_ms  pairs(n)"
    )
    for run in table["runs"]:
        metrics = run["metrics"]
        fields = [
            metrics[key]
            for key in ("shortlist_recall", "shortlist_loss", "top_k_membership_loss", "top_k_order_loss")
        ]
        changes = run["vs_baseline"]
        latency = run["latency_ms"] or {}
        counts = "/".join(str(changes[k]) for k in ("wins", "ties", "losses")) if changes else "-"

        yield "  ".join(
            [
                run["name"],
                str(run["complete_queries"]),
                metric(metrics["ndcg"]),
                display(changes["mean_delta"] if changes else None),
                counts,
                *map(metric, fields),
                display(latency.get("p50")),
                display(latency.get("p95")),
                metric(run["scored_pairs"]),
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--cutoff", type=int, default=10)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.cutoff < 1 or args.samples < 100:
        parser.error("use a positive cutoff and at least 100 bootstrap samples")
    try:
        table = build_table(args.panel, args.runs, args.cutoff, args.samples, args.seed)
        payload = json.dumps(table, ensure_ascii=False, allow_nan=False, indent=2)
        if args.json:
            write_json_stdout(payload, hint="use UTF-8 stdout")
        else:
            print("\n".join(lines(table)))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
