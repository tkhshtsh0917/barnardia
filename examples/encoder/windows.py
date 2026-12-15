"""Sample matched uniform and hard training windows from judged retrieval results."""

import argparse
import json
import random
from pathlib import Path

from barnardia.rerank.retrieval import shortlist_order, validate_weight
from barnardia.train.features.panels import load_panel


def windows(row, width, seed, prior):
    """Keep the designated positive and sample only judged alternatives."""
    candidates = row["candidates"]
    validate_weight(prior)
    if any(item["gain"] is not None and type(item["gain"]) is not int for item in candidates):
        raise ValueError("expected integer gains of 0 or 1, or null")

    anchor = next((item for item in candidates if item["id"] == row["anchor"]), None)
    if anchor is None:
        raise ValueError("unknown anchor ID")
    if anchor["gain"] != 1 or width < 3:
        raise ValueError("expected a positive anchor and width >= 3")

    eligible = [i for i, item in enumerate(candidates) if item is not anchor and item["gain"] is not None]
    order = shortlist_order([item["score"] for item in candidates], prior)
    eligible_ids = set(eligible)
    hard = [i for i in order if i in eligible_ids]
    rng = random.Random(f"{seed}/{row['id']}")
    if len(eligible) < width - 1:
        raise ValueError("too few judged alternatives")

    def select(indices):
        documents = [anchor, *(candidates[i] for i in indices)]
        rng.shuffle(documents)
        return {
            "id": row["id"],
            "query": row["query"],
            "candidates": [{key: doc[key] for key in ("id", "text", "gain")} for doc in documents],
        }

    return select(rng.sample(eligible, width - 1)), select(hard[: width - 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--prior", type=float, default=0.0)
    args = parser.parse_args()

    rows, _ = load_panel(args.source)
    pairs = [windows(row, args.width, args.seed, args.prior) for row in rows]
    args.output.mkdir()
    for index, name in enumerate(("uniform", "hard")):
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as output:
            for pair in pairs:
                print(json.dumps(pair[index], ensure_ascii=False), file=output)


if __name__ == "__main__":
    main()
