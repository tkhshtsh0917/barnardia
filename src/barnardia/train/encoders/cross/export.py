"""Export a trained cross-encoder checkpoint as a Transformers model directory."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from barnardia.train.encoders.embedding.snapshot import verify_snapshot

from .checkpoint import load_inference_model
from .output import publish_directory


def from_run(
    directory: Path, model: Path | None, arm: str | None, seed: int | None = None
) -> tuple[Path, Path, int]:
    report = json.loads((directory / "training.json").read_text())
    arms = report["arms"]
    if arm is None:
        if len(arms) != 1:
            raise ValueError("choose a training arm with --arm")
        (arm,) = arms
    if arm not in arms:
        raise ValueError(f"unknown training arm: {arm}")

    base = model or Path(report["base"])
    verify_snapshot(base, report.get("base_sha256"))
    if seed is None:
        selected = arms[arm]["chosen"]
    else:
        matches = [run for run in arms[arm]["runs"] if run["seed"] == seed]
        if len(matches) != 1:
            raise ValueError(f"expected one run for seed {seed} in {arm}")
        selected = matches[0]

    checkpoint = (directory / selected["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(directory.resolve()):
        raise ValueError("the checkpoint must be inside the training directory")
    return base, checkpoint, report["max_length"]


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--model", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--training", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--seed", type=int, help="Export a specific run instead of the validation winner")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.checkpoint and args.seed is not None:
        parser.error("--seed requires --training")
    if args.checkpoint and (args.model is None or args.arm is not None):
        parser.error("--checkpoint requires --model and does not accept --arm")

    try:
        base, checkpoint, length = (
            from_run(args.training, args.model, args.arm, args.seed)
            if args.training
            else (args.model, args.checkpoint, None)
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    model = load_inference_model(base, checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if length is not None:
        if type(length) is not int or length < 1:
            parser.error("invalid effective length in training.json")
        tokenizer.model_max_length = min(tokenizer.model_max_length, length)
        model.config.barnardia_max_length = tokenizer.model_max_length
    with publish_directory(args.output) as output:
        model.save_pretrained(output)
        tokenizer.save_pretrained(output)


if __name__ == "__main__":
    main()
