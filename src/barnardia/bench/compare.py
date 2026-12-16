"""Compare benchmark reports for the same frozen candidate panel."""

import argparse
import json
from pathlib import Path

from barnardia.train.features.panels import load_panel

from .artifacts import read_artifact
from .comparison_metrics import compare
from .diagnostics import add_diagnostics


def main(argv: list[str] | None = None) -> None:
    """Read validated reports and write a deterministic paired comparison."""
    parser = argparse.ArgumentParser(prog="barnardia bench --kind compare", description=__doc__)
    parser.add_argument("--kind", required=True, choices=("compare",), help=argparse.SUPPRESS)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--baseline-method", help="Score field in a full-score benchmark report")
    parser.add_argument("--candidate-method", help="Score field in a full-score benchmark report")
    parser.add_argument(
        "--baseline-first", type=Path, help="Standalone first-stage score report for a cascade"
    )
    parser.add_argument(
        "--candidate-first", type=Path, help="Standalone first-stage score report for a cascade"
    )
    parser.add_argument(
        "--diagnostics", action="store_true", help="Include first-result changes and unjudged document IDs"
    )
    parser.add_argument("--cutoff", type=int, default=10)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New JSON file. Defaults to stdout.")
    parser.add_argument("panel", type=Path)
    args = parser.parse_args(argv)

    if args.cutoff < 1 or args.samples < 100:
        parser.error("use a positive cutoff and at least 100 bootstrap samples")

    try:
        payload = render(args)
        if args.output is None:
            print(payload)
        else:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(payload + "\n")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))


def render(args: argparse.Namespace) -> str:
    panel, digest = load_panel(args.panel)
    baseline = read_artifact(
        args.baseline, panel, digest, args.cutoff, args.baseline_method, args.baseline_first
    )
    candidate = read_artifact(
        args.candidate, panel, digest, args.cutoff, args.candidate_method, args.candidate_first
    )
    report = compare(panel, baseline, candidate, args.cutoff, args.samples, args.seed)
    if args.diagnostics:
        add_diagnostics(report, panel, baseline, candidate)

    return json.dumps({"panel_sha256": digest, **report}, ensure_ascii=False, allow_nan=False)
