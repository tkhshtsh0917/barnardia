"""Measure validation-selected cross-encoders by scoring one query at a time."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from barnardia.bench.metrics import means, paired_interval, query_metrics
from barnardia.train.encoders.cross.checkpoint import restore
from barnardia.train.encoders.cross.data import load_split
from barnardia.train.features.jqara import read_groups


@torch.inference_mode()
def measure(model, tokenizer, split, max_length):
    queries, docs, labels = split
    width = labels.shape[1]

    def run(index):
        span = slice(index * width, (index + 1) * width)
        tokens = tokenizer(
            queries[span],
            docs[span],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model(**tokens).logits
        if logits.shape != (width, 1) or not logits.isfinite().all():
            raise ValueError("invalid paired logits")
        return logits[:, 0]

    for index in range(min(5, len(labels))):
        run(index)
    scores, elapsed = [], []
    for index in range(len(labels)):
        started = time.perf_counter()
        score = run(index)
        ranking = score.argsort(descending=True, stable=True)
        elapsed.append(1000 * (time.perf_counter() - started))
        scores.append(score)
        assert len(ranking) == width
    p95 = sorted(elapsed)[(95 * len(elapsed) + 99) // 100 - 1]
    scores = torch.stack(scores)
    return query_metrics(scores, labels), scores, elapsed, median(elapsed), p95


def load_panels(matched, unseen):
    sources = json.loads((matched / "metadata.json").read_text())["sources"]
    test = read_groups(sources["test"])
    dev = read_groups(sources["dev"])
    return {
        "validation": load_split(matched, "validation", dev),
        "matched_test": load_split(matched, "test", test),
        "unseen_test": load_split(unseen, "test", test),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("training", "matched", "unseen", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--teacher-model", type=Path, help="Optional teacher baseline")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    training = json.loads((args.training / "training.json").read_text())
    panels = load_panels(args.matched, args.unseen)
    arms = {"tiny_base": (training["base"], None)}
    for name, record in training["arms"].items():
        arms[name] = (training["base"], args.training / record["chosen"]["checkpoint"])
    if args.teacher_model is not None:
        arms["teacher_310m"] = (args.teacher_model, None)
    report = {name: {} for name in panels}
    bases, raw = {}, {}
    for arm, (base, checkpoint) in arms.items():
        print(f"Evaluating {arm}", flush=True)
        model = AutoModelForSequenceClassification.from_pretrained(base, local_files_only=True).eval()
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        if checkpoint:
            restore(model, checkpoint)
        raw[arm] = {}
        for name, split in panels.items():
            metrics, scores, elapsed, p50, p95 = measure(model, tokenizer, split, training["max_length"])
            if arm == "tiny_base":
                bases[name] = metrics
            record = {"queries": len(scores), **means(metrics), "p50_ms": p50, "p95_ms": p95}
            record["ndcg_delta_vs_tiny_base"] = paired_interval(metrics["ndcg10"], bases[name]["ndcg10"])
            report[name][arm] = record
            raw[arm][name] = {"scores": scores, "elapsed_ms": elapsed, "ndcg10": metrics["ndcg10"]}
            print(name, json.dumps(record), flush=True)
    for name in panels:
        for objective in ("listwise", "setwise"):
            distilled = f"{objective}-distilled"
            supervised = f"{objective}-supervised"
            if distilled not in raw or supervised not in raw:
                continue
            report[name][distilled]["ndcg_delta_vs_supervised"] = paired_interval(
                raw[distilled][name]["ndcg10"], raw[supervised][name]["ndcg10"]
            )
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(raw, args.output / "per-query.pt")
    (args.output / "evaluation.json").write_text(
        json.dumps(
            {"threads": args.threads, "max_length": training["max_length"], "panels": report},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
