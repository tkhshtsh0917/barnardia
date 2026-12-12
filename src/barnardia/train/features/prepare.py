"""Encode fixed-width, binary-judged candidate panels for ranking-head training."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch

from barnardia.train.encoders.embedding._ruri import ruri_config
from barnardia.train.encoders.embedding.encoder import EncoderConfig, TransformerEncoder
from barnardia.train.encoders.embedding.formats import FEATURE_FORMAT_VERSION
from barnardia.train.encoders.embedding.snapshot import snapshot_digest

from .panels import load_panel, normalize_question

SPLITS = ("train", "validation", "test")


def validate_panel(rows: list[dict[str, Any]], name: str, seen: set[str], identifiers: set[str]) -> None:
    """Require rectangular panels with judged candidates and disjoint questions."""
    width = len(rows[0]["candidates"])
    if width < 3 or any(len(row["candidates"]) != width for row in rows):
        raise ValueError(f"{name} needs a fixed width of at least three")

    for row in rows:
        question = normalize_question(row["query"])
        if not question or question in seen or row["id"] in identifiers:
            raise ValueError(f"{name} contains an empty or repeated query")

        labels = [doc["gain"] for doc in row["candidates"]]
        if None in labels or 1 not in labels:
            raise ValueError(f"{name} requires complete binary grades and a positive candidate")
        seen.add(question)
        identifiers.add(row["id"])


def encode_panel(encoder: TransformerEncoder, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Encode the fixed windows without changing document IDs, order, or grades."""
    questions = [row["query"] for row in rows]
    windows = [row["candidates"] for row in rows]
    unique = sorted({doc["text"] for window in windows for doc in window}, key=lambda text: (len(text), text))

    vectors = dict(zip(unique, encoder.encode(unique), strict=True))
    return {
        "query": encoder.encode(questions, query=True),
        "docs": torch.stack([torch.stack([vectors[doc["text"]] for doc in window]) for window in windows]),
        "labels": torch.tensor([[doc["gain"] for doc in window] for window in windows]).float(),
        "qids": [row["id"] for row in rows],
        "doc_ids": [[doc["id"] for doc in window] for window in windows],
    }


def prepare_features(
    inputs: dict[str, Path],
    snapshot: Path,
    output: Path,
    config: EncoderConfig,
    device: str = "cpu",
) -> None:
    """Validate, encode, and publish a complete feature directory."""
    if output.exists():
        raise FileExistsError(output)

    panels = {name: load_panel(inputs[name]) for name in SPLITS}
    seen: set[str] = set()
    identifiers: set[str] = set()
    for name, (rows, _) in panels.items():
        validate_panel(rows, name, seen, identifiers)

    fingerprint = snapshot_digest(snapshot)
    encoder = TransformerEncoder(snapshot, config, device)
    metadata = {
        "format_version": FEATURE_FORMAT_VERSION,
        "encoder_config": asdict(config),
        "encoder_sha256": fingerprint,
        "max_length": config.max_length,
        "pooling": config.pooling,
        "panel_sha256": {name: digest for name, (_, digest) in panels.items()},
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".barnardia-features-", dir=output.parent) as temporary:
        prepared = Path(temporary) / "features"
        prepared.mkdir()

        for name, (rows, _) in panels.items():
            torch.save(encode_panel(encoder, rows), prepared / f"{name}.pt")
            print(f"Encoded {name}: {len(rows)} queries", flush=True)

        (prepared / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        prepared.rename(output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (*SPLITS, "encoder", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    recipe = parser.add_mutually_exclusive_group()
    recipe.add_argument("--config", type=Path, help="JSON EncoderConfig")
    recipe.add_argument("--preset", choices=("ruri",), help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    if args.config:
        config = EncoderConfig(**json.loads(args.config.read_text()))
    else:
        config = ruri_config() if args.preset == "ruri" else EncoderConfig()
    torch.set_num_threads(4)
    prepare_features(
        {name: getattr(args, name) for name in SPLITS}, args.encoder, args.output, config, args.device
    )


if __name__ == "__main__":
    main()
