"""Prepare deterministic JQaRA windows from local, pinned Parquet files."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch

from barnardia.train.encoders.embedding._ruri import load_ruri_encoder

from .panels import normalize_question


def read_groups(path):
    groups = defaultdict(list)
    columns = ["q_id", "question", "passage_row_id", "title", "text", "label"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        for row in batch.to_pylist():
            groups[row["q_id"]].append(row)
    return groups


def ordered(groups, salt):
    return sorted(groups, key=lambda qid: hashlib.sha256(f"{salt}:{qid}".encode()).digest())


def select(groups, ids, count, seen, width):
    selected = []
    for qid in ids:
        rows = groups[qid]
        question = normalize_question(rows[0]["question"])
        if question in seen or len(rows) != width:
            continue
        if len({row["passage_row_id"] for row in rows}) != width:
            raise ValueError(f"duplicate candidate IDs in {qid}")
        labels = {row["label"] for row in rows}
        if not labels <= {0, 1}:
            raise ValueError(f"invalid binary judgments in {qid}")
        if labels != {0, 1}:
            continue
        seen.add(question)
        selected.append(rows)
        if len(selected) == count:
            return selected
    raise ValueError(f"only {len(selected)} eligible queries, requested {count}")


def encode(encoder, groups):
    questions = [rows[0]["question"] for rows in groups]
    texts = [[f"{row['title'] or ''} {row['text'] or ''}" for row in rows] for rows in groups]
    unique = sorted({text for window in texts for text in window}, key=lambda text: (len(text), text))
    vectors = dict(zip(unique, encoder.encode(unique), strict=True))
    return {
        "query": encoder.encode(questions, query=True),
        "docs": torch.stack([torch.stack([vectors[text] for text in window]) for window in texts]),
        "labels": torch.tensor([[row["label"] for row in rows] for rows in groups]).float(),
        "qids": [rows[0]["q_id"] for rows in groups],
        "doc_ids": [[row["passage_row_id"] for row in rows] for rows in groups],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dev", "test", "upstream", "encoder", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    dev, test = read_groups(args.dev), read_groups(args.test)
    upstream = {
        normalize_question(question)
        for question in pq.read_table(args.upstream, columns=["anc"])["anc"].to_pylist()
    }
    seen = upstream | {normalize_question(rows[0]["question"]) for rows in dev.values()}
    previous = set(ordered(test, "barnardia-test-v1")[:12])
    previous.update([qid for qid in ordered(test, "barnardia-first-token-v1") if qid not in previous][:12])
    held_out = select(
        test, [qid for qid in ordered(test, "barnardia-model-v1") if qid not in previous], 128, seen, 100
    )
    seen = {normalize_question(rows[0]["question"]) for rows in test.values()}
    dev_order = ordered(dev, "barnardia-model-v1")
    validation = select(dev, dev_order, 64, seen, 50)
    train = select(dev, dev_order, 256, seen, 50)
    encoder = load_ruri_encoder(args.encoder, device=args.device)
    query_splits = {}
    for name, groups in (("train", train), ("validation", validation), ("test", held_out)):
        print(f"Encoding {name} ({len(groups)} queries)", flush=True)
        features = encode(encoder, groups)
        torch.save(features, args.output / f"{name}.pt")
        query_splits[name] = features["qids"]
    (args.output / "query-splits.json").write_text(json.dumps(query_splits, indent=2) + "\n")
    metadata = {
        "encoder": str(args.encoder),
        "max_length": encoder.max_length,
        "pooling": encoder.pooling,
        "sources": {name: str(getattr(args, name)) for name in ("dev", "test", "upstream")},
        "device": args.device,
        "excluded_prior_test_ids": sorted(previous),
        "upstream_exact_test_matches": sum(
            normalize_question(rows[0]["question"]) in upstream for rows in test.values()
        ),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
