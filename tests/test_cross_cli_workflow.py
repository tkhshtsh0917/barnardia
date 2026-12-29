"""Exercise cross-encoder training, export and evaluation from the CLI."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_cross_context import run
from test_installed_workflow import make_snapshot
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    ModernBertConfig,
)

from barnardia.rerank.scorers import cross_scorer
from barnardia.train.encoders.cross.output import publish_directory


def write_panel(path: Path, question: str) -> dict:
    request = {
        "query": question,
        "candidates": [
            {"id": "a", "text": "candidate", "gain": 0},
            {"id": "b", "text": "query", "gain": 1},
            {"id": "c", "text": "query candidate", "gain": 0},
        ],
    }
    path.write_text(json.dumps({"id": path.stem, **request}) + "\n", encoding="utf-8")
    return {
        "query": question,
        "candidates": [{k: d[k] for k in ("id", "text")} for d in request["candidates"]],
    }


def snapshot_at(snapshot: Path, architecture: str, *, extra_tokens: tuple[str, ...] = ()) -> None:
    make_snapshot(snapshot, extra_tokens=extra_tokens)
    config = AutoConfig.from_pretrained(snapshot, num_labels=1)
    if architecture == "modernbert":
        config = ModernBertConfig(
            num_labels=1,
            vocab_size=config.vocab_size,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=24,
            max_position_embeddings=384,
            pad_token_id=config.pad_token_id,
        )
    AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)


def cli(*args, request=None):
    if request is None:
        result = run("barnardia", *args)
    else:
        import subprocess

        result = subprocess.run(
            [sys.executable, "-I", "-m", "barnardia", *map(str, args)],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("architecture", ["bert", "modernbert"])
def test_train_export_rank_and_benchmark(tmp_path: Path, architecture: str) -> None:
    model, trained, exported, reports = [tmp_path / key for key in ("model", "run", "export", "scores")]
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_panel(train, "training query")
    request = write_panel(validation, "validation query")
    snapshot_at(model, architecture)
    length = 300 if architecture == "modernbert" else 12

    arguments = (
        "cross",
        "--model",
        model,
        "--train-panel",
        train,
        "--validation-panel",
        validation,
        "--output",
        trained,
        "--objectives",
        "setwise",
        "--epochs",
        "1",
        "--seeds",
        "42",
        "--max-length",
        str(length),
    )
    if architecture == "bert":
        failure = run("barnardia", "train", *arguments, "--set-size", "3")
        assert failure.returncode == 2
        assert "--set-size must be smaller than the training window width" in failure.stderr
        assert not trained.exists()

    cli("train", *arguments)
    assert json.loads((trained / "training.json").read_text())["set_size"] == 2
    cli("train", "export-cross", "--training", trained, "--output", exported)
    assert AutoTokenizer.from_pretrained(exported).model_max_length == length
    with patch("barnardia.rerank.scorers.score", return_value=torch.zeros(1)) as score:
        cross_scorer(exported, "cpu")("query", ["candidate"])
    assert score.call_args.args[5] == length

    result = json.loads(cli("rerank", "--cross-encoder", exported, request=request))
    cli("bench", "--kind", "local", "--cross-encoder", exported, "--output", reports, validation)
    row = json.loads((reports / "validation.json").read_text())["rows"][0]
    assert row["result"]["ids"] == result["ids"]


def test_training_rejects_missing_frozen_weights_and_can_initialize_head(tmp_path: Path) -> None:
    model, trained, exported = [tmp_path / name for name in ("model", "run", "export")]
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_panel(train, "training query")
    write_panel(validation, "validation query")
    snapshot_at(model, "bert")
    arguments = (
        "barnardia",
        "train",
        "cross",
        "--model",
        model,
        "--train-panel",
        train,
        "--validation-panel",
        validation,
        "--output",
        trained,
        "--objectives",
        "listwise",
        "--epochs",
        "1",
        "--seeds",
        "42",
    )

    snapshot = model / "model.safetensors"
    embedding = "bert.embeddings.word_embeddings.weight"
    weights = load_file(snapshot)
    staged = tmp_path / "staged.safetensors"
    save_file({key: value for key, value in weights.items() if key != embedding}, staged)
    staged.replace(snapshot)

    failure = run(*arguments)
    assert failure.returncode == 2
    assert "missing weights not saved by training" in failure.stderr
    assert embedding in failure.stderr
    assert not trained.exists()

    save_file({key: value for key, value in weights.items() if not key.startswith("classifier.")}, staged)
    staged.replace(snapshot)
    cli(*arguments[1:])
    cli("train", "export-cross", "--training", trained, "--output", exported)
    assert load_file(exported / "model.safetensors").keys() == weights.keys()


def test_output_is_retryable_and_never_overwrites(tmp_path: Path) -> None:
    output = tmp_path / "model"

    def fail_midway():
        with publish_directory(output) as staging:
            (staging / "partial").touch()
            raise ValueError("training failed")

    with pytest.raises(ValueError, match="training failed"):
        fail_midway()
    assert not output.exists()

    with publish_directory(output) as staging:
        (staging / "done").touch()
    with pytest.raises(FileExistsError), publish_directory(output):
        pytest.fail("existing directory was accepted")
    assert list(output.iterdir()) == [output / "done"]


@pytest.mark.parametrize("objective", ["lambdarank", "top1"])
def test_train_and_export_rank_swaps(tmp_path: Path, objective: str) -> None:

    base = tmp_path / "base"
    snapshot_at(base, "bert")
    train, valid = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    write_panel(train, "training question")
    write_panel(valid, "held out question")

    output = tmp_path / "training"
    result = run(
        "barnardia",
        "train",
        "cross",
        "--model",
        base,
        "--train-panel",
        train,
        "--validation-panel",
        valid,
        "--objectives",
        objective,
        "--seeds",
        "42",
        "--epochs",
        "1",
        "--output",
        output,
    )
    assert result.returncode == 0, result.stderr

    target = tmp_path / "export"
    exported = run(
        "barnardia",
        "train",
        "export-cross",
        "--training",
        output,
        "--arm",
        f"{objective}-supervised",
        "--output",
        target,
    )
    assert exported.returncode == 0, exported.stderr
    assert (target / "config.json").is_file()
