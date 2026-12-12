"""Score the exact cached windows with a local single-logit cross-encoder."""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from barnardia.rerank.cross_encoder import score
from barnardia.train.features.jqara import read_groups

from .checkpoint import load_inference_model
from .data import inputs_for


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("features", "model", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    metadata = json.loads((args.features / "metadata.json").read_text())
    dev, test = (read_groups(metadata["sources"][split]) for split in ("dev", "test"))
    try:
        model = load_inference_model(args.model)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    model = model.to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    args.output.mkdir(parents=True, exist_ok=False)
    timings = {}
    for name, groups in (("train", dev), ("validation", dev), ("test", test)):
        data = torch.load(args.features / f"{name}.pt", weights_only=True)
        queries, docs = inputs_for(groups, data)
        started = time.monotonic()
        print(f"Scoring {name}: {len(docs)} pairs", flush=True)
        logits = score(model, tokenizer, queries, docs, args.batch_size, args.max_length, args.device)
        timings[name] = {"seconds": time.monotonic() - started, "pairs": len(docs)}
        torch.save(
            dict(qids=data["qids"], doc_ids=data["doc_ids"], scores=logits.reshape(data["labels"].shape)),
            args.output / f"{name}.pt",
        )
        print(timings[name], flush=True)
    manifest = {
        "model": str(args.model),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "device": args.device,
        "timings": timings,
    }
    (args.output / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
