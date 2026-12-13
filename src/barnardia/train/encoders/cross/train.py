"""Fine-tune a local single-logit cross-encoder on judged query windows."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from barnardia.rerank.cross_encoder import pair_token_limit
from barnardia.train.distillation import read_teacher, teacher_distribution
from barnardia.train.features.jqara import read_groups

from .data import load_split
from .fit import fit, pair_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "features", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument(
        "--objectives", nargs="+", choices=("listwise", "setwise"), default=["listwise", "setwise"]
    )
    parser.add_argument(
        "--modes", nargs="+", choices=("supervised", "distilled"), default=["supervised", "distilled"]
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-queries", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--teacher-weight", type=float, default=1.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.batch_queries, args.max_length) < 1:
        parser.error("epochs, threads, batch size and length must be positive")
    if not (0 < args.lr < float("inf") and 0 < args.teacher_weight < float("inf")):
        parser.error("learning rate and teacher weight must be positive and finite")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    if "distilled" in args.modes and args.teacher is None:
        parser.error("distilled training requires --teacher")
    if len(set(args.objectives)) != len(args.objectives) or len(set(args.modes)) != len(args.modes):
        parser.error("objectives and modes must be distinct")
    torch.set_num_threads(args.threads)
    metadata = json.loads((args.features / "metadata.json").read_text())
    groups = read_groups(metadata["sources"]["dev"])
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    teacher = (
        teacher_distribution(read_teacher(args.features, args.teacher, "train"))
        if "distilled" in args.modes
        else None
    )

    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True)
    try:
        max_length = pair_token_limit(model, tokenizer, args.max_length)
    except ValueError as error:
        parser.error(str(error))
    del model

    splits = []
    for name in ("train", "validation"):
        split = load_split(args.features, name, groups)
        splits.append((pair_batches(split, tokenizer, max_length), split[2]))

    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "base": str(args.model),
        "epochs": args.epochs,
        "max_length": max_length,
        "requested_max_length": args.max_length,
        "lr": args.lr,
        "teacher_weight": args.teacher_weight,
        "batch_queries": args.batch_queries,
        "threads": args.threads,
        "train_queries": len(splits[0][1]),
        "arms": {},
    }
    for objective in args.objectives:
        for mode in args.modes:
            dist = teacher if mode == "distilled" else None
            arm = f"{objective}-{mode}"
            results = []
            for seed in args.seeds:
                directory = args.output / f"{arm}-{seed}"
                directory.mkdir()
                result = fit(args, tokenizer, *splits, objective, dist, seed, directory)
                results.append(dict(result, checkpoint=f"{directory.name}/delta.pt"))
                print(arm, json.dumps(result), flush=True)
            report["arms"][arm] = {
                "runs": results,
                "chosen": max(results, key=lambda result: result["validation"]["ndcg10"]),
            }
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
