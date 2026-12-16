"""Check optimizer scope and full checkpoint recovery across encoder layouts."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from test_cross_cli_workflow import cli, snapshot_at, write_panel
from test_cross_context import run
from torch import nn

from barnardia.train.encoders.cross.checkpoint import load_inference_model, load_training_model
from barnardia.train.encoders.cross.layers import restrict_updates


@pytest.mark.parametrize(("architecture", "depth"), [("bert", 0), ("modernbert", 1)])
def test_tune_export_and_restore(tmp_path: Path, architecture: str, depth: int) -> None:
    base, trained, export = [tmp_path / key for key in ("base", "trained", "export")]
    snapshot_at(base, architecture)
    train, valid = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    write_panel(train, "train query")
    write_panel(valid, "valid query")

    args = (
        "train",
        "cross",
        "--model",
        base,
        "--train-panel",
        train,
        "--validation-panel",
        valid,
        "--output",
        trained,
        "--epochs",
        "1",
        "--seeds",
        "42",
        "--objectives",
        "listwise",
        "--train-last-layers",
    )
    failure = run("barnardia", *args, "999")
    assert failure.returncode == 2
    assert "exceeds the encoder depth" in failure.stderr
    assert not trained.exists()

    cli(*args, str(depth))
    assert json.loads((trained / "training.json").read_text())["train_last_layers"] == depth
    cli("train", "export-cross", "--training", trained, "--output", export)
    delta = next(trained.glob("*/delta.pt"))
    restored = load_inference_model(base, delta).state_dict()
    exported = load_inference_model(export).state_dict()

    original = load_training_model(base, depth)
    changed = set()
    for key, param in original.named_parameters():
        assert torch.equal(restored[key], exported[key])
        if not torch.equal(restored[key], param):
            assert param.requires_grad
            changed.add(key)

    assert any("classifier" in name for name in changed)
    assert any("layers.0." in name for name in changed) == bool(depth)


def test_only_last_block_updates() -> None:
    model = nn.Module()
    model.base_model = nn.Module()
    layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    model.base_model.layers = layers
    model.classifier = nn.Linear(2, 1)

    restrict_updates(model, 1)
    assert not layers[0].weight.requires_grad
    assert layers[1].weight.requires_grad
    assert model.classifier.weight.requires_grad

    layers[0] = layers[1]
    with pytest.raises(ValueError, match="share parameters"):
        restrict_updates(model, 1)


def test_frozen_random_weights_are_rejected(tmp_path: Path) -> None:
    base = tmp_path / "base"
    snapshot_at(base, "bert")
    model = load_inference_model(base)
    missing = next(name for name, _ in model.named_parameters() if "encoder.layer." in name)

    with patch("barnardia.train.encoders.cross.checkpoint.load_classifier", return_value=(model, {missing})):
        with pytest.raises(ValueError, match="missing weights"):
            load_training_model(base, 0)


def test_invalid_scope() -> None:
    model = nn.Module()
    model.base_model = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        restrict_updates(model, -1)
    with pytest.raises(ValueError, match="stack"):
        restrict_updates(model, 1)
    with pytest.raises(ValueError, match="no trainable"):
        restrict_updates(model, 0)
