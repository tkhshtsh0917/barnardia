"""Export a trained cross-encoder checkpoint as a Transformers model directory."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from barnardia.rerank.cross_encoder import pair_token_limit
from barnardia.train.encoders.embedding.snapshot import verify_snapshot

from .checkpoint import load_inference_model
from .output import publish_directory


def from_run(
    directory: Path, model: Path | None, arm: str | None, seed: int | None = None
) -> tuple[Path, Path, int]:
    """Resolve the base, selected checkpoint and effective training limit."""
    return _run_settings(directory, model, arm, seed)[:3]


def _run_settings(
    directory: Path, model: Path | None, arm: str | None, seed: int | None
) -> tuple[Path, Path, int, int]:
    report = json.loads((directory / "training.json").read_text())
    arms = report["arms"]
    if arm is None:
        if len(arms) != 1:
            raise ValueError("choose a training arm with --arm")
        (arm,) = arms
    if arm not in arms:
        raise ValueError(f"unknown training arm: {arm}")

    length = report.get("max_length")
    if type(length) is not int or length < 2:
        raise ValueError("invalid effective length in training.json")

    # Older reports recorded only the effective limit.
    requested = report.get("requested_max_length", length)
    if type(requested) is not int or requested < length:
        raise ValueError("invalid requested length in training.json")

    base = model or Path(report["base"])
    verify_snapshot(base, report.get("base_sha256"))
    if seed is None:
        selected = arms[arm]["chosen"]
    else:
        runs = arms[arm]["runs"]
        if (
            type(seed) is not int
            or not isinstance(runs, list)
            or any(not isinstance(run, dict) or type(run.get("seed")) is not int for run in runs)
        ):
            raise ValueError("invalid seed in training.json")
        matches = [run for run in runs if run["seed"] == seed]
        if len(matches) != 1:
            raise ValueError(f"expected one run for seed {seed} in {arm}")
        selected = matches[0]

    if "seed" in selected and type(selected["seed"]) is not int:
        raise ValueError("invalid seed in training.json")

    checkpoint = (directory / selected["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(directory.resolve()):
        raise ValueError("the checkpoint must be inside the training directory")
    return base, checkpoint, length, requested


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
        base, checkpoint, length, requested = (
            _run_settings(args.training, args.model, args.arm, args.seed)
            if args.training
            else (args.model, args.checkpoint, None, None)
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    model = load_inference_model(base, checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if length is not None:
        try:
            if pair_token_limit(model, tokenizer, requested) != length:
                parser.error("effective length does not match the requested and model limits")
        except ValueError as error:
            parser.error(str(error))
        tokenizer.model_max_length = min(tokenizer.model_max_length, length)
        model.config.barnardia_max_length = tokenizer.model_max_length
    with publish_directory(args.output) as output:
        model.save_pretrained(output)
        tokenizer.save_pretrained(output)


if __name__ == "__main__":
    main()
