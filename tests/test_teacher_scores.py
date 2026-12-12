"""Check teacher score generation through the installed CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_installed_workflow import make_snapshot
from test_jqara import write_judged_windows
from transformers import AutoConfig, AutoModelForSequenceClassification


@pytest.fixture
def teacher_inputs(tmp_path: Path) -> tuple[Path, Path]:
    snapshot = tmp_path / "model"
    make_snapshot(snapshot)
    config = AutoConfig.from_pretrained(snapshot, num_labels=1)
    config.save_pretrained(snapshot)

    features = tmp_path / "features"
    features.mkdir()
    sources = {}
    for split in ("dev", "test"):
        path = tmp_path / f"{split}.parquet"
        write_judged_windows(path, split, queries=1, width=3)
        sources[split] = str(path)
    (features / "metadata.json").write_text(json.dumps({"sources": sources}))

    for name, split in (("train", "dev"), ("validation", "dev"), ("test", "test")):
        torch.save(
            {"qids": [f"{split}-0"], "doc_ids": [[2, 0, 1]], "labels": torch.tensor([[0, 1, 1]])},
            features / f"{name}.pt",
        )

    return snapshot, features


def teacher_command(snapshot: Path, features: Path, output: Path) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-m",
        "barnardia.train.encoders.cross.teacher",
        "--features",
        str(features),
        "--model",
        str(snapshot),
        "--output",
        str(output),
        "--threads",
        "1",
    ]


def test_teacher_requires_complete_model_before_writing_scores(
    tmp_path: Path, teacher_inputs: tuple[Path, Path]
) -> None:
    snapshot, features = teacher_inputs
    output = tmp_path / "scores"
    command = teacher_command(snapshot, features, output)
    incomplete = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False
    )
    assert incomplete.returncode != 0
    assert "missing inference weights: classifier.bias, classifier.weight" in incomplete.stderr
    assert not output.exists()

    config = AutoConfig.from_pretrained(snapshot, max_position_embeddings=8)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)
    subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=True)

    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["max_length"] == 8
    for name, split in (("train", "dev"), ("validation", "dev"), ("test", "test")):
        result = torch.load(output / f"{name}.pt", weights_only=True)
        assert result["qids"] == [f"{split}-0"]
        assert result["doc_ids"] == [[2, 0, 1]]
        assert result["scores"].shape == (1, 3)
        assert result["scores"].isfinite().all()


@pytest.mark.parametrize("batch_size", ["0", "-1"])
def test_teacher_rejects_nonpositive_batch_size(
    tmp_path: Path, teacher_inputs: tuple[Path, Path], batch_size: str
) -> None:
    snapshot, features = teacher_inputs
    config = AutoConfig.from_pretrained(snapshot)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)

    output = tmp_path / "scores"
    command = teacher_command(snapshot, features, output) + ["--batch-size", batch_size]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode != 0
    assert "batch size, threads and max length must be positive" in result.stderr
    assert not output.exists()


def test_teacher_rejects_model_context_too_short_for_a_pair(
    tmp_path: Path, teacher_inputs: tuple[Path, Path]
) -> None:
    snapshot, features = teacher_inputs
    config = AutoConfig.from_pretrained(snapshot, max_position_embeddings=4)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)

    output = tmp_path / "scores"
    result = subprocess.run(
        teacher_command(snapshot, features, output),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode != 0
    assert "at least one token for query and document each" in result.stderr
    assert not output.exists()


def test_teacher_rejects_misaligned_windows_without_publishing_partial_scores(
    tmp_path: Path, teacher_inputs: tuple[Path, Path]
) -> None:
    snapshot, features = teacher_inputs
    config = AutoConfig.from_pretrained(snapshot)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)
    torch.save(
        {"qids": ["dev-0", "dev-0"], "doc_ids": [[2], [2, 0, 1]], "labels": torch.tensor([[0, 1], [0, 1]])},
        features / "validation.pt",
    )

    output = tmp_path / "scores"
    result = subprocess.run(
        teacher_command(snapshot, features, output),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode != 0
    assert "candidate manifest does not match labels" in result.stderr
    assert not output.exists()
