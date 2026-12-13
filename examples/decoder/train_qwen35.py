"""Fit and score local Qwen3.5 LoRA adapters with first-token ranking losses."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import mlx.core as mx
from first_fit import train
from first_panel import EncodedWindow, order, windows
from qwen35_first import FirstScorer, fingerprint


def score_window(scorer: FirstScorer, row: EncodedWindow) -> dict:
    """Measure prompt encoding and one scored forward pass."""
    started = time.perf_counter()
    logits = scorer.logits(scorer.prefix(row.tokens), row.ids).tolist()
    elapsed = time.perf_counter() - started + row.encoding_seconds
    return dict(
        id=row.id,
        ids=list(row.candidate_ids),
        order=order(logits),
        scores=logits,
        valid=True,
        seconds=elapsed,
        usage={"prompt_tokens": row.tokens.shape[1], "completion_tokens": 0},
    )


def benchmark(args: argparse.Namespace, model_sha: str, rows: list[dict]) -> dict:
    """Convert logits to the saved benchmark format used by Barnardia."""
    adapter_sha = (
        sha256((args.adapter / "adapters.safetensors").read_bytes()).hexdigest() if args.adapter else None
    )
    return dict(
        kind="decoder",
        panel_sha256=sha256(args.panel.read_bytes()).hexdigest(),
        model_sha256=model_sha,
        adapter_sha256=adapter_sha,
        model_id=args.model.name,
        device=str(mx.default_device()),
        timing_scope="local_scores",
        rows=[
            dict(
                id=row["id"],
                ids=row["ids"],
                scores={"score": row["scores"]},
                seconds=row["seconds"],
                usage_summary=dict(
                    known_total_tokens=row["usage"]["prompt_tokens"],
                    unknown_total_attempts=0,
                    unknown_send_calls=0,
                ),
            )
            for row in rows
        ],
    )


@contextmanager
def score_output(path: Path) -> Iterator[TextIO]:
    """Publish a completed file without replacing another writer's output."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)

    with TemporaryDirectory(dir=path.parent, prefix=".barnardia-score-") as directory:
        staged = Path(directory) / "scores"
        with staged.open("x", encoding="utf-8") as output:
            yield output
        path.hardlink_to(staged)


def score(args: argparse.Namespace) -> None:
    """Score whole windows and write observations or a comparable benchmark."""
    scorer = FirstScorer(args.model)
    model_sha = fingerprint(args.model)
    if args.adapter is not None:
        scorer.restore_adapter(args.adapter, model_sha)
    data = windows(args.panel, scorer, args.max_tokens)
    warmup = windows(args.warmup_panel, scorer, args.max_tokens, take=3) if args.warmup_panel else data[:3]
    for row in warmup:
        mx.eval(scorer.logits(scorer.prefix(row.tokens), row.ids))
    with score_output(args.output) as output:
        if args.format == "benchmark":
            json.dump(
                benchmark(args, model_sha, [score_window(scorer, row) for row in data]),
                output,
                allow_nan=False,
            )
        else:
            for row in data:
                print(json.dumps(score_window(scorer, row), allow_nan=False), file=output, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    modes = parser.add_subparsers(dest="mode", required=True)
    fitting = modes.add_parser("train")
    fitting.add_argument("--train-panel", type=Path, required=True)
    fitting.add_argument("--validation-panel", type=Path, required=True)
    fitting.add_argument("--output", type=Path, required=True)
    fitting.add_argument(
        "--objectives", nargs="+", default=["listwise", "setwise"], choices=("listwise", "setwise")
    )
    fitting.add_argument("--learning-rate", type=float, default=2e-4)
    fitting.add_argument("--epochs", type=int, default=2)
    fitting.add_argument("--set-size", type=int, default=3)
    fitting.add_argument("--seed", type=int, default=42)
    scoring = modes.add_parser("score")
    scoring.add_argument("--panel", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--adapter", type=Path)
    scoring.add_argument("--warmup-panel", type=Path)
    scoring.add_argument("--format", default="jsonl", choices=("jsonl", "benchmark"))
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.mode == "train":
        if args.epochs < 1 or not 0 < args.learning_rate < float("inf"):
            parser.error("epochs and learning rate must be positive and finite")
        if len(args.objectives) != len(set(args.objectives)):
            parser.error("objectives must be distinct")
        train(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
