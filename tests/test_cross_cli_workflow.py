"""Exercise cross-encoder training, export and evaluation from the CLI."""

import json
import sys
from pathlib import Path

import pytest
from test_cross_context import run
from test_installed_workflow import make_snapshot
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    ModernBertConfig,
)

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


def snapshot_at(snapshot: Path, architecture: str) -> None:
    make_snapshot(snapshot)
    config = AutoConfig.from_pretrained(snapshot, num_labels=1)
    if architecture == "modernbert":
        config = ModernBertConfig(
            num_labels=1,
            vocab_size=config.vocab_size,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=24,
            max_position_embeddings=32,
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

    cli(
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
        "setwise",
        "--epochs",
        "1",
        "--seeds",
        "42",
        "--max-length",
        "12",
    )
    cli("train", "export-cross", "--training", trained, "--output", exported)
    assert AutoTokenizer.from_pretrained(exported).model_max_length == 12

    result = json.loads(cli("rerank", "--cross-encoder", exported, request=request))
    cli("bench", "--kind", "local", "--cross-encoder", exported, "--output", reports, validation)
    row = json.loads((reports / "validation.json").read_text())["rows"][0]
    assert row["result"]["ids"] == result["ids"]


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
