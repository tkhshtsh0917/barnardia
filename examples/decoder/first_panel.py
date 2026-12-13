"""Prepare judged JSONL windows for the Qwen3.5 first-token ranking recipe."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from random import Random

import mlx.core as mx
from qwen35_first import FirstScorer, encode_window

from barnardia.train.features.panels import normalize_question


@dataclass(frozen=True)
class EncodedWindow:
    """Carry one prompt's model inputs and binary relevance labels."""

    id: str
    normalized_query: str
    tokens: mx.array
    ids: mx.array
    candidate_ids: tuple[str, ...]
    labels: tuple[int, ...]
    pool_positives: int
    encoding_seconds: float


def windows(
    path: Path, scorer: FirstScorer, limit: int, shuffle: Random | None = None, *, take: int | None = None
) -> list[EncodedWindow]:
    """Validate judged data and optionally reorder candidates for training."""
    result = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line in islice(source, take):
            row = json.loads(line)
            docs = list(row["candidates"])
            if shuffle is not None:
                shuffle.shuffle(docs)
            candidate_ids = tuple(doc["id"] for doc in docs)
            if row["id"] in seen or len(set(candidate_ids)) != len(docs):
                raise ValueError("query and candidate IDs must be unique at their respective levels")
            seen.add(row["id"])
            gains = tuple(doc["gain"] for doc in docs)
            if any(type(gain) is not int or gain not in (0, 1) for gain in gains):
                raise ValueError("the recipe requires binary judgments for every candidate")
            positives = row.get("pool_positives", sum(gains))
            if type(positives) is not int or positives < sum(gains):
                raise ValueError("pool_positives must cover the known positives")
            query = row["query"]
            start = time.perf_counter()
            tokens, ids = encode_window(scorer.tokenizer, query, [doc["text"] for doc in docs], limit)
            elapsed = time.perf_counter() - start
            result.append(
                EncodedWindow(
                    row["id"],
                    normalize_question(query),
                    tokens,
                    ids,
                    candidate_ids,
                    gains,
                    positives,
                    elapsed,
                )
            )

    if not result:
        raise ValueError("input panel is empty")
    return result


def order(scores: list[float]) -> list[int]:
    """Sort finite logits, using the displayed position as a deterministic tie breaker."""
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("non-finite candidate logits")
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def ndcg(ranking: list[int], window: EncodedWindow) -> float:
    """Compute nDCG@10 for a validation window whose pool has a known positive."""
    actual = sum(
        window.labels[index] / math.log2(position + 2) for position, index in enumerate(ranking[:10])
    )
    ideal = sum(1 / math.log2(position + 2) for position in range(min(window.pool_positives, 10)))
    return actual / ideal
