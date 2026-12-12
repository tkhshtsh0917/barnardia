"""Build width- and difficulty-matched Japanese reranking windows."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch

from barnardia.train.encoders.embedding._ruri import load_ruri_encoder
from barnardia.train.features.jqara import encode, ordered, read_groups, select

from .panels import normalize_question

WIDTH = 20
STRATUM_RATIOS = {"train": 3, "validation": 1, "test": 2}


def make_windows(features):
    """Keep two judged positives and six negatives from each cosine rank tercile."""
    windows = defaultdict(list)
    for index, qid in enumerate(features["qids"]):
        labels = features["labels"][index]
        positives = torch.where(labels == 1)[0]
        negatives = torch.where(labels == 0)[0]
        if len(positives) < 2 or len(negatives) < WIDTH - 2:
            continue
        seed = int.from_bytes(hashlib.sha256(qid.encode()).digest()[:8], "big")
        generator = torch.Generator().manual_seed(seed)
        cosine = features["docs"][index] @ features["query"][index]
        chosen = [positives[torch.randperm(len(positives), generator=generator)[:2]]]
        neg_order = negatives[cosine[negatives].argsort(descending=True, stable=True)]
        for bucket in neg_order.tensor_split(3):
            chosen.append(bucket[torch.randperm(len(bucket), generator=generator)[:6]])
        kept = torch.cat(chosen).sort().values
        ranked_labels = labels[kept][cosine[kept].argsort(descending=True, stable=True)]
        ranks = torch.where(ranked_labels == 1)[0] + 1
        signature = tuple(0 if rank <= 5 else 1 if rank <= 10 else 2 for rank in ranks.tolist())
        windows[signature].append((index, kept))
    return windows


def match(windows):
    matched = {name: [] for name in STRATUM_RATIOS}
    strata = {}
    for signature in sorted(windows["train"]):
        sizes = {name: len(windows[name].get(signature, [])) for name in matched}
        units = min(sizes[name] // ratio for name, ratio in STRATUM_RATIOS.items())
        strata[str(signature)] = {"eligible": sizes, "units": units}
        for name, ratio in STRATUM_RATIOS.items():
            matched[name].extend(windows[name].get(signature, [])[: units * ratio])
    if not matched["test"]:
        raise ValueError("no shared difficulty strata")
    return matched, strata


def extract(features, chosen):
    indices = [index for index, _ in chosen]
    return {
        "query": features["query"][indices],
        "docs": torch.stack([features["docs"][i, kept] for i, kept in chosen]),
        "labels": torch.stack([features["labels"][i, kept] for i, kept in chosen]),
        "qids": [features["qids"][i] for i in indices],
        "doc_ids": [[features["doc_ids"][i][j] for j in kept.tolist()] for i, kept in chosen],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dev", "test", "upstream", "encoder", "v1-splits", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    dev, test = read_groups(args.dev), read_groups(args.test)
    upstream = {
        normalize_question(q) for q in pq.read_table(args.upstream, columns=["anc"])["anc"].to_pylist()
    }
    holdout_seen = upstream | {normalize_question(rows[0]["question"]) for rows in dev.values()}
    previous = set(json.loads(args.v1_splits.read_text())["test"])
    original = set(ordered(test, "barnardia-test-v1")[:12])
    original.update([qid for qid in ordered(test, "barnardia-first-token-v1") if qid not in original][:12])
    held_out = select(
        test,
        [qid for qid in ordered(test, "barnardia-matched-v2") if qid not in previous | original],
        180,
        holdout_seen,
        100,
    )
    dev_seen = {normalize_question(rows[0]["question"]) for rows in test.values()}
    dev_order = ordered(dev, "barnardia-matched-v2")
    validation = select(dev, dev_order, 128, dev_seen, 50)
    train = select(dev, dev_order, 384, dev_seen, 50)
    encoder = load_ruri_encoder(args.encoder)
    pools = {}
    for name, groups in (("train", train), ("validation", validation), ("test", held_out)):
        print(f"Encoding {name}: {len(groups)} queries", flush=True)
        pools[name] = encode(encoder, groups)
    matched, strata = match({name: make_windows(split) for name, split in pools.items()})
    args.output.mkdir(parents=True, exist_ok=False)
    for name, choices in matched.items():
        torch.save(extract(pools[name], choices), args.output / f"{name}.pt")
        print(f"Matched {name}: {len(choices)} queries", flush=True)
    metadata = {
        "encoder": str(args.encoder),
        "max_length": encoder.max_length,
        "pooling": encoder.pooling,
        "width": WIDTH,
        "strata": strata,
        "excluded_test_ids": sorted(previous | original),
        "sources": {name: str(getattr(args, name)) for name in ("dev", "test", "upstream")},
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
