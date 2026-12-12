"""Train and evaluate ranking heads on cached query windows."""

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="barnardia train", description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--teacher-weight", type=float, default=1.0)
    args = parser.parse_args(argv)
    if not 0 < args.teacher_weight < float("inf"):
        parser.error("teacher weight must be positive and finite")
    if args.epochs < 1 or not 0 < args.lr or len(set(args.seeds)) != len(args.seeds):
        parser.error("use positive epochs and learning rate, and distinct seeds")
    from .encoders.embedding.experiment import run

    run(args)
