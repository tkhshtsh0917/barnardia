"""Replay deterministic dealt schedules and compare two bounded policy searches."""

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from statistics import mean


@dataclass(frozen=True, order=True)
class Policy:
    width: int
    quota: int
    partition: str

    def finalists(self, ids, scores):
        hands = math.ceil(len(ids) / self.width)
        if self.partition == "dealt":
            windows = [ids[i::hands] for i in range(hands)]
        else:
            # Mirror the balanced contiguous Rust partition.
            small, extra = divmod(len(ids), hands)
            starts = [i * small + min(i, extra) for i in range(hands + 1)]
            windows = [ids[a:b] for a, b in pairwise(starts)]
        kept = [doc for hand in windows for doc in sorted(hand, key=scores.get, reverse=True)[: self.quota]]
        return sorted(kept, key=scores.get, reverse=True)


def evaluate(policy, rows):
    ndcg, survived, counts = [], [], []
    for row in rows:
        ids, gold = row["ids"], row["gold"]
        scores = dict(zip(ids, row["scores"], strict=True))
        finalists = policy.finalists(ids, scores)
        survived.append(gold in finalists)
        rank = next((i for i, doc in enumerate(finalists[:10]) if doc == gold), None)
        ndcg.append(0 if rank is None else 1 / math.log2(rank + 2))
        counts.append(len(ids) + len(finalists))
    return {"ndcg10": mean(ndcg), "finalist_recall": mean(survived), "scored_pairs": mean(counts)}


def search(rows, candidates, budget, seed, evolve):
    """Only the development panel is visible to either search."""
    if not 1 <= budget <= len(candidates):
        raise ValueError("budget exceeds the unique legal policies")
    rng = random.Random(seed)
    available = sorted(candidates)
    archive = []
    while len(archive) < budget:
        if evolve and len(archive) >= 4:
            parent = rng.choice(sorted(archive, key=lambda row: row[0], reverse=True)[:4])[1]
            distances = {
                policy: (
                    abs(policy.width - parent.width) / 5
                    + abs(policy.quota - parent.quota)
                    + (policy.partition != parent.partition)
                )
                for policy in available
            }
            closest = min(distances.values())
            candidate = rng.choice([policy for policy in available if distances[policy] == closest])
        else:
            candidate = rng.choice(available)
        available.remove(candidate)
        metrics = evaluate(candidate, rows)
        value = metrics["ndcg10"] - 0.001 * metrics["scored_pairs"]
        archive.append((value, candidate, metrics))
    return max(archive, key=lambda row: (row[0], -row[2]["scored_pairs"])), archive


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scores", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--budget", default=16, type=int)
    args = cli.parse_args()
    data = json.loads(args.scores.read_text())
    if (
        not data["validation"]
        or not data["test"]
        or any(len(row["ids"]) != 100 for split in data.values() for row in split)
    ):
        cli.error("all queries must have exactly 100 candidates")
    policies = [
        Policy(w, q, partition)
        for w in (10, 15, 20, 25, 30, 35, 40)
        for q in range(1, 10)
        for partition in ("dealt", "contiguous")
        if 10 <= math.ceil(100 / w) * q <= min(w, 25)
    ]
    fixed = Policy(20, 4, "dealt")
    result = {
        "fixed": {name: evaluate(fixed, split) for name, split in data.items()},
        "budget": args.budget,
        "policy_count": len(policies),
        "runs": [],
    }
    for seed in (42, 43, 44, 45, 46):
        for evolve in (False, True):
            best, archive = search(data["validation"], policies, args.budget, seed, evolve)
            result["runs"].append(
                {
                    "seed": seed,
                    "search": "evolution" if evolve else "random",
                    "policy": asdict(best[1]),
                    "validation": best[2],
                    "test": evaluate(best[1], data["test"]),
                    "archive": [{"value": v, "policy": asdict(p), **m} for v, p, m in archive],
                }
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
