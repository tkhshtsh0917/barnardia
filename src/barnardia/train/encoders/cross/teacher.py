"""Score the exact cached windows with a local single-logit cross-encoder."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from transformers import AutoTokenizer

from barnardia.rerank.cross_encoder import pair_token_limit, score
from barnardia.train.features.jqara import read_groups

from .checkpoint import load_inference_model
from .data import inputs_for
from .panel_teacher import write_panel_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path)
    source.add_argument("--train-panel", type=Path)
    for flag in ("model", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.max_length) < 1:
        parser.error("batch size, threads and max length must be positive")
    return args


def write_scores(args: argparse.Namespace, model: Any, tokenizer: Any, max_length: int, output: Path) -> None:
    """Score each split and record the effective settings beside the tensors."""
    metadata = json.loads((args.features / "metadata.json").read_text())
    dev, test = (read_groups(metadata["sources"][split]) for split in ("dev", "test"))
    timings = {}
    for name, groups in (("train", dev), ("validation", dev), ("test", test)):
        data = torch.load(args.features / f"{name}.pt", weights_only=True)
        queries, docs = inputs_for(groups, data)
        started = time.monotonic()
        print(f"Scoring {name}: {len(docs)} pairs", flush=True)
        logits = score(model, tokenizer, queries, docs, args.batch_size, max_length, args.device)
        timings[name] = {"seconds": time.monotonic() - started, "pairs": len(docs)}
        torch.save(
            dict(qids=data["qids"], doc_ids=data["doc_ids"], scores=logits.reshape(data["labels"].shape)),
            output / f"{name}.pt",
        )
        print(timings[name], flush=True)
    manifest = {
        "model": str(args.model),
        "max_length": max_length,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "device": args.device,
        "timings": timings,
    }
    (output / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit(f"output exists: {args.output}")

    torch.set_num_threads(args.threads)
    try:
        model = load_inference_model(args.model)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        max_length = pair_token_limit(model, tokenizer, args.max_length)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    model = model.to(args.device).eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".barnardia-teacher-", dir=args.output.parent) as directory:
        staging = Path(directory) / "scores"
        staging.mkdir()
        writer = write_panel_scores if args.train_panel else write_scores
        writer(args, model, tokenizer, max_length, staging)

        if args.output.exists() or args.output.is_symlink():
            raise SystemExit(f"output exists: {args.output}")
        staging.rename(args.output)


if __name__ == "__main__":
    main()
