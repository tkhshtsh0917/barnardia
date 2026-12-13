"""Score frozen candidate JSONL files with a local checkpoint."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from barnardia.rerank.scorers import Scorer, cascade_scorer, cross_scorer, embedding_scorer
from barnardia.train.encoders.embedding.encoder import EncoderConfig
from barnardia.train.encoders.embedding.snapshot import snapshot_digest
from barnardia.train.features.panels import load_panel

from .artifacts import cross_pairs


def score_panel(rows: list[dict[str, Any]], digest: str, scorer: Scorer) -> dict[str, Any]:
    for row in rows[:5]:
        scorer(row["query"], [doc["text"] for doc in row["candidates"]])

    records = []

    for row in rows:
        docs = row["candidates"]
        start = time.perf_counter()
        scores = scorer(row["query"], [doc["text"] for doc in docs])
        elapsed = time.perf_counter() - start

        if any(v.shape != (len(docs),) or not v.isfinite().all() for v in scores.values()):
            raise ValueError(f"invalid scores for {row['id']}")

        records.append(
            {
                "id": row["id"],
                "ids": [doc["id"] for doc in docs],
                "scores": {k: v.tolist() for k, v in scores.items()},
                "seconds": elapsed,
            }
        )

    return {"panel_sha256": digest, "rows": records}


def main(argv: list[str] | None = None, *, summarize=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("embedding", "cross"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--head", type=Path, nargs="*", default=[])
    parser.add_argument("--encoder-config", type=Path, help="JSON encoder recipe for embedding benchmarks")
    parser.add_argument("--final-model", type=Path)
    parser.add_argument("--shortlist", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("panels", type=Path, nargs="+")
    args = parser.parse_args(argv)

    if args.kind == "cross" and (args.head or args.encoder_config):
        parser.error("--head and --encoder-config are only supported with --kind embedding")
    if (args.final_model is not None or args.shortlist is not None) and (
        args.kind != "cross" or args.final_model is None or not args.shortlist or args.shortlist < 1
    ):
        parser.error("a cascade requires --kind cross, --final-model and positive --shortlist")

    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)

    config = None
    if args.encoder_config:
        config = EncoderConfig(**json.loads(args.encoder_config.read_text()))

    scorer = (
        cross_scorer(args.model, args.device)
        if args.kind == "cross"
        else embedding_scorer(
            args.model,
            args.device,
            args.head,
            config=config,
        )
    )
    if args.final_model is not None:
        scorer = cascade_scorer(scorer, cross_scorer(args.final_model, args.device), args.shortlist)

    metadata = {
        "kind": args.kind,
        "device": args.device,
        "model_id": args.model.name,
        "torch": torch.__version__,
    }
    if args.kind == "cross":
        metadata.update(model_sha256=snapshot_digest(args.model), timing_scope="local_scores")
    if args.final_model is not None:
        metadata.update(
            final_model_id=args.final_model.name,
            final_model_sha256=snapshot_digest(args.final_model),
            shortlist=args.shortlist,
        )

    for path in args.panels:
        panel, digest = load_panel(path)
        dest = args.output / f"{path.stem}.json"
        if dest.exists():
            raise FileExistsError(dest)

        result = score_panel(panel, digest, scorer)
        result.update(metadata)
        if args.kind == "cross":
            for row in result["rows"]:
                row["scored_pairs"] = cross_pairs(len(row["ids"]), args.shortlist)
        if summarize is not None:
            result["summary"] = summarize(panel, result)
            print(json.dumps(result["summary"], allow_nan=False))
        with dest.open("x") as file:
            json.dump(result, file, allow_nan=False)
        print(f"{path.stem}: {len(panel)} queries", flush=True)


if __name__ == "__main__":
    main()
