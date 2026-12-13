"""Fit LoRA on cached prefixes with matched training arms."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean

import mlx.core as mx
import mlx.nn as nn
from first_objectives import listwise, setwise
from first_panel import EncodedWindow, ndcg, order, windows
from mlx.optimizers import Adam, clip_grad_norm
from qwen35_first import ADAPTER_RECIPE, FirstScorer, fingerprint

from barnardia.train.encoders.cross.output import publish_directory


@dataclass(frozen=True)
class CachedWindow:
    """Reuse the identical frozen decoder prefix for each training arm."""

    row: EncodedWindow
    prefix: mx.array
    labels: mx.array


def collect(scorer: FirstScorer, rows: list[EncodedWindow]) -> list[CachedWindow]:
    """Materialize the frozen states before building a gradient graph."""
    cache = []
    for index, row in enumerate(rows):
        prefix = scorer.prefix(row.tokens)
        mx.eval(prefix)
        cache.append(CachedWindow(row, prefix, mx.array(row.labels, dtype=mx.float32)))
        if (index + 1) % 64 == 0:
            print(f"Cached {index + 1}/{len(rows)} prefixes", flush=True)
    return cache


def supervised_loss(scorer: FirstScorer, name: str, size: int) -> Callable:
    """Differentiate logits through the adapted final decoder block."""

    def loss(prefix: mx.array, ids: mx.array, labels: mx.array) -> mx.array:
        logits = scorer.logits(prefix, ids)
        return listwise(logits, labels) if name == "listwise" else setwise(logits, labels, size)

    return nn.value_and_grad(scorer.last_block, loss)


def fit_epoch(
    scorer: FirstScorer, data: list[CachedWindow], indices: list[int], gradient: Callable, optimizer: Adam
) -> float:
    """Optimize once per question, using the same order for both objectives."""
    losses = []
    for index in indices:
        window = data[index]
        loss, grads = gradient(window.prefix, window.row.ids, window.labels)
        grads, _ = clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(scorer.last_block, grads)
        mx.eval(scorer.last_block.trainable_parameters(), optimizer.state, loss)
        losses.append(loss.item())
    result = fmean(losses)
    if not math.isfinite(result):
        raise ValueError("non-finite training loss")
    return result


def save(output: Path, scorer: FirstScorer, configuration: dict) -> None:
    """Save only the LoRA tensors and reproducibility metadata."""
    mx.save_safetensors(str(output / "adapters.safetensors"), scorer.adapter_weights())
    (output / "adapter_config.json").write_text(json.dumps(configuration, indent=2) + "\n")


def train_arm(
    args: argparse.Namespace,
    destination: Path,
    objective: str,
    training: list[CachedWindow],
    validation: list[CachedWindow],
    common: dict,
) -> None:
    """Train one objective and preserve the best validation epoch."""
    mx.random.seed(args.seed)
    indices = list(range(len(training)))
    random = Random(args.seed)
    scorer = FirstScorer(args.model)
    scorer.add_adapter()
    if not scorer.adapter_weights():
        raise ValueError("no trainable parameters matched the final attention block")
    gradient = supervised_loss(scorer, objective, args.set_size)
    optimizer = Adam(learning_rate=args.learning_rate)
    best = -1.0
    history = []
    output = destination / objective
    output.mkdir()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(indices)
        started = time.perf_counter()
        loss = fit_epoch(scorer, training, indices, gradient, optimizer)
        quality = fmean(
            ndcg(order(scorer.logits(item.prefix, item.row.ids).tolist()), item.row) for item in validation
        )
        observed = dict(epoch=epoch, loss=loss, ndcg10=quality, seconds=time.perf_counter() - started)
        history.append(observed)
        print(json.dumps({"objective": objective, **observed}), flush=True)
        if quality > best:
            save(output, scorer, dict(common, objective=objective, chosen=observed))
            best = quality
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")


def train(args: argparse.Namespace) -> None:
    """Apply matched training settings to the requested loss functions."""
    scorer = FirstScorer(args.model)
    training, validation = (
        windows(args.train_panel, scorer, args.max_tokens, Random(args.seed)),
        windows(args.validation_panel, scorer, args.max_tokens),
    )
    if any(set(row.labels) != {0, 1} for row in training):
        raise ValueError("every training window needs a positive and a negative")
    if {row.id for row in training} & {row.id for row in validation} or {
        row.normalized_query for row in training
    } & {row.normalized_query for row in validation}:
        raise ValueError("training and validation questions must be disjoint by ID and normalized text")
    if "setwise" in args.objectives and any(not 1 <= args.set_size < len(row.labels) for row in training):
        raise ValueError("set size must be positive and smaller than each training window")

    validation = [row for row in validation if row.pool_positives > 0]
    if not validation:
        raise ValueError("validation requires at least one question with a known positive")

    common = {
        "base_sha256": fingerprint(args.model),
        "train_sha256": sha256(args.train_panel.read_bytes()).hexdigest(),
        "validation_sha256": sha256(args.validation_panel.read_bytes()).hexdigest(),
        **ADAPTER_RECIPE,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "learning_rate": args.learning_rate,
        "set_size": args.set_size,
    }
    with publish_directory(args.output) as output:
        frozen_train, frozen_validation = collect(scorer, training), collect(scorer, validation)
        del scorer
        for objective in args.objectives:
            train_arm(args, output, objective, frozen_train, frozen_validation, common)
