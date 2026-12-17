"""Fine-tune a local single-logit cross-encoder on judged query windows."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from barnardia.rerank.cross_encoder import pair_token_limit
from barnardia.train.distillation import read_teacher, teacher_distribution
from barnardia.train.encoders.embedding.snapshot import snapshot_digest
from barnardia.train.features.jqara import read_groups
from barnardia.train.objectives import default_set_size

from .checkpoint import load_training_model
from .data import judged_panels, load_split
from .fit import fit, pair_batches
from .output import publish_directory
from .panel_teacher import read_panel_scores


def parser_for(prog: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    for flag in ("model", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path, help="Legacy matched training windows")
    source.add_argument("--train-panel", type=Path, help="Judged training JSONL")
    parser.add_argument("--validation-panel", type=Path, help="Judged validation JSONL")
    parser.add_argument("--teacher", type=Path)
    parser.add_argument(
        "--objectives",
        nargs="+",
        choices=("listwise", "setwise", "lambdarank", "top1"),
        default=["listwise", "setwise"],
    )
    parser.add_argument("--modes", nargs="+", choices=("supervised", "distilled"))
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--set-size",
        type=int,
        help="Target subset size (default: at most 3 and below the training window width)",
    )
    parser.add_argument(
        "--train-last-layers",
        type=int,
        help="Update the head and the last N encoder blocks (0 for the head alone)",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-queries", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--teacher-weight", type=float, default=1.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    parser = parser_for(prog)
    args = parser.parse_args(argv)
    if args.modes is None:
        args.modes = ["supervised"] if args.train_panel and not args.teacher else ["supervised", "distilled"]
    if bool(args.train_panel) != bool(args.validation_panel):
        parser.error("supply --train-panel and --validation-panel together")
    if args.train_panel and args.teacher and "distilled" not in args.modes:
        parser.error("--teacher requires distilled mode")
    if min(args.epochs, args.threads, args.batch_queries, args.max_length) < 1:
        parser.error("epochs, threads, batch size and length must be positive")
    if args.set_size is not None and args.set_size < 1:
        parser.error("--set-size must be positive")
    if not (0 < args.lr < float("inf") and 0 < args.teacher_weight < float("inf")):
        parser.error("learning rate and teacher weight must be positive and finite")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    if "distilled" in args.modes and args.teacher is None:
        parser.error("distilled training requires --teacher")
    if len(set(args.objectives)) != len(args.objectives) or len(set(args.modes)) != len(args.modes):
        parser.error("objectives and modes must be distinct")
    torch.set_num_threads(args.threads)
    raw_splits, panels = load_inputs(args)
    width = raw_splits[0][2].shape[1]
    if args.set_size is None:
        args.set_size = default_set_size(width)
    if "setwise" in args.objectives and args.set_size >= width:
        parser.error("--set-size must be smaller than the training window width")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    teacher = metadata = None
    if "distilled" in args.modes:
        if args.train_panel:
            scores, metadata = read_panel_scores(args.teacher, panels["train"], raw_splits[0][2].shape)
        else:
            scores = read_teacher(args.features, args.teacher, "train")
        teacher = teacher_distribution(scores)

    try:
        model = load_training_model(args.model, args.train_last_layers)
        max_length = pair_token_limit(model, tokenizer, args.max_length)
    except ValueError as error:
        parser.error(str(error))
    del model

    splits = [(pair_batches(split, tokenizer, max_length), split[2]) for split in raw_splits]
    report = {
        "base": str(args.model.resolve()),
        "base_sha256": snapshot_digest(args.model),
        "panel_sha256": panels,
        "epochs": args.epochs,
        "max_length": max_length,
        "requested_max_length": args.max_length,
        "set_size": args.set_size,
        "lr": args.lr,
        "teacher_weight": args.teacher_weight,
        "batch_queries": args.batch_queries,
        "threads": args.threads,
        "train_queries": len(splits[0][1]),
        "arms": {},
    }
    if args.train_last_layers is not None:
        report["train_last_layers"] = args.train_last_layers
    if metadata is not None:
        report["teacher"] = metadata

    with publish_directory(args.output) as output:
        report["arms"] = train_arms(args, tokenizer, splits, teacher, output)
        (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def load_inputs(args: argparse.Namespace) -> tuple[list, dict[str, str]]:
    if args.train_panel:
        return judged_panels(args.train_panel, args.validation_panel)

    metadata = json.loads((args.features / "metadata.json").read_text())
    groups = read_groups(metadata["sources"]["dev"])
    return [load_split(args.features, name, groups) for name in ("train", "validation")], {}


def train_arms(args: argparse.Namespace, tokenizer, splits: list, teacher, output: Path) -> dict:
    arms = {}
    for objective in args.objectives:
        for mode in args.modes:
            dist = teacher if mode == "distilled" else None
            arm = f"{objective}-{mode}"
            results = []
            for seed in args.seeds:
                directory = output / f"{arm}-{seed}"
                directory.mkdir()
                result = fit(args, tokenizer, *splits, objective, dist, seed, directory)
                results.append(dict(result, checkpoint=f"{directory.name}/delta.pt"))
                print(arm, json.dumps(result), flush=True)
            arms[arm] = {
                "runs": results,
                "chosen": max(results, key=lambda result: result["validation"]["ndcg10"]),
            }
    return arms


if __name__ == "__main__":
    main()
