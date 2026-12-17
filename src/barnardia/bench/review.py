"""Blind paired review of changed first results on a frozen text panel."""

import hashlib
import json
from dataclasses import dataclass
from random import Random

from .artifacts import Artifact


@dataclass(frozen=True)
class Pair:
    index: int
    key: str
    query: str
    texts: list[str]
    swapped: bool


def pairs(panel: list[dict], baseline: Artifact, candidate: Artifact, seed: int) -> list[Pair]:
    """Keep the private side mapping separate from the review manifest."""
    rng = Random(seed)
    result = []
    for i, (row, a, b) in enumerate(zip(panel, baseline.rankings, candidate.rankings, strict=True)):
        if not a.positions or not b.positions:
            raise ValueError("review requires a first result from both methods")

        query = row.get("query")
        texts = [row["candidates"][rank.positions[0]].get("text") for rank in (a, b)]
        if not all(isinstance(s, str) and s.strip() for s in [query, *texts]):
            raise ValueError("review requires query and first-result text")
        if texts[0] == texts[1]:
            continue

        swapped = bool(rng.getrandbits(1))
        if swapped:
            texts.reverse()
        payload = json.dumps([row["id"], query, texts], ensure_ascii=False).encode()
        key = hashlib.sha256(payload).hexdigest()
        result.append(Pair(i, key, query, texts, swapped))

    rng.shuffle(result)
    return result


def manifest(changes: list[Pair]) -> list[dict]:
    """Expose only the opaque review key and the inputs needed for judgment."""
    return [dict(key=p.key, query=p.query, texts=p.texts) for p in changes]


def _labels(records: list[dict]) -> dict[str, list[str]]:
    if not isinstance(records, list):
        raise ValueError("expected a list of review labels")

    labels = {}
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("key"), str):
            raise ValueError("missing review key")
        key = row["key"]
        if key in labels:
            raise ValueError("duplicate review key")
        values = row.get("labels")
        if (
            not isinstance(values, list)
            or len(values) != 2
            or any(v not in ("Y", "P", "N", "U") for v in values)
        ):
            raise ValueError("expected two Y/P/N/U labels per review key")
        labels[key] = values
    return labels


def review_delta(changes: list[Pair], records: list[dict], total: int, samples: int, seed: int) -> dict:
    """Estimate the paired Hit@1 difference, treating unknowns as misses in the point estimate."""
    labels = _labels(records)
    if labels.keys() != {pair.key for pair in changes}:
        raise ValueError("review labels do not match the changed pairs")

    deltas = [0] * total
    lower = upper = 0
    for pair in changes:
        values = labels[pair.key]
        before, after = reversed(values) if pair.swapped else values
        deltas[pair.index] = int(after == "Y") - int(before == "Y")
        lower += int(after == "Y") - int(before in ("Y", "U"))
        upper += int(after in ("Y", "U")) - int(before == "Y")

    interval = None
    if total > 1:
        rng = Random(seed)
        draws = sorted(sum(rng.choices(deltas, k=total)) / total for _ in range(samples))
        interval = [draws[(samples * p - 1) // 1000] for p in (25, 975)]
    return dict(
        queries=total,
        changed=len(changes),
        wins=deltas.count(1),
        losses=deltas.count(-1),
        delta=sum(deltas) / total,
        unknown_bounds=[lower / total, upper / total],
        interval_95=interval,
    )
