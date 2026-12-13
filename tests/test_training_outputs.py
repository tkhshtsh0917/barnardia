"""Check teacher output recovery and the resulting distillation checkpoints."""

import errno
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_teacher_scores import teacher_command
from test_teacher_scores import teacher_inputs as teacher_inputs
from transformers import AutoConfig, AutoModelForSequenceClassification

from barnardia.train.encoders.cross import teacher


def test_teacher_publication_failure_leaves_no_partial_scores(tmp_path, teacher_inputs, monkeypatch):
    snapshot, features = teacher_inputs
    config = AutoConfig.from_pretrained(snapshot)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)
    output = tmp_path / "scores"
    monkeypatch.setattr(sys, "argv", teacher_command(snapshot, features, output)[3:])
    files_before = set(tmp_path.iterdir())
    rename = Path.rename

    def fail_publication(source, target):
        if target == output or (target.parent == output and any(output.iterdir())):
            raise OSError(errno.ENOSPC, "simulated teacher publication failure")
        return rename(source, target)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "rename", fail_publication)
        fault.setattr(Path, "replace", fail_publication)
        with pytest.raises(OSError, match="simulated teacher publication failure"):
            teacher.main()

    assert not output.exists()
    assert set(tmp_path.iterdir()) == files_before
    teacher.main()
    assert {path.name for path in output.iterdir()} == {
        "train.pt",
        "validation.pt",
        "test.pt",
        "metadata.json",
    }


@pytest.fixture
def scored_features(tmp_path: Path, teacher_inputs: tuple[Path, Path]) -> tuple[Path, Path, Path]:
    snapshot, features = teacher_inputs
    metadata_path = features / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["max_length"] = 16
    metadata_path.write_text(json.dumps(metadata))

    teacher_scores = tmp_path / "teacher"
    teacher_scores.mkdir()
    for split in ("train", "validation", "test"):
        feature_path = features / f"{split}.pt"
        data = torch.load(feature_path, weights_only=True)
        data["query"] = torch.tensor([[1.0, 0.0]])
        data["docs"] = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]])
        torch.save(data, feature_path)

        torch.save(
            {"qids": data["qids"], "doc_ids": data["doc_ids"], "scores": torch.tensor([[0.0, 0.9, 0.8]])},
            teacher_scores / f"{split}.pt",
        )

    return snapshot, features, teacher_scores


def training_command(
    runner: str, scored_features: tuple[Path, Path, Path], output: Path, epochs: int
) -> list[str]:
    snapshot, features, teacher_scores = scored_features
    command = [sys.executable, "-I", "-m"]
    if runner == "embedding":
        command += ["barnardia", "train"]
    else:
        config = AutoConfig.from_pretrained(snapshot)
        AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)
        command += [
            "barnardia.train.encoders.cross.train",
            "--model",
            str(snapshot),
            "--modes",
            "distilled",
            "--objectives",
            "listwise",
        ]
    return command + [
        "--features",
        str(features),
        "--teacher",
        str(teacher_scores),
        "--output",
        str(output),
        "--epochs",
        str(epochs),
        "--seeds",
        "42",
    ]


@pytest.mark.parametrize(
    ("runner", "invalid_split", "report", "num_checkpoints"),
    [
        ("embedding", "test", "metrics.json", 8),
        ("cross", "train", "training.json", 1),
    ],
)
def test_invalid_teacher_allows_training_retry(
    tmp_path: Path,
    scored_features: tuple[Path, Path, Path],
    runner: str,
    invalid_split: str,
    report: str,
    num_checkpoints: int,
) -> None:
    score_path = scored_features[2] / f"{invalid_split}.pt"
    scores = torch.load(score_path, weights_only=True)
    scores["scores"][0, 0] = float("nan")
    torch.save(scores, score_path)

    output = tmp_path / "run"
    command = training_command(runner, scored_features, output, epochs=1)
    rejected = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert rejected.returncode != 0
    assert f"teacher scores do not match the feature manifest for {invalid_split}" in rejected.stderr
    assert not output.exists()

    corrected = torch.load(score_path, weights_only=True)
    corrected["scores"][0, 0] = 0.0
    torch.save(corrected, score_path)
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads((output / report).read_text())
    assert len(list(output.rglob("*.pt"))) == num_checkpoints


@pytest.mark.parametrize(("runner", "num_heads"), [("embedding", 4), ("cross", 1)])
@pytest.mark.parametrize("score_case", ["large", "requires_grad"])
def test_distillation_saves_finite_weights(
    tmp_path: Path,
    scored_features: tuple[Path, Path, Path],
    runner: str,
    num_heads: int,
    score_case: str,
) -> None:
    score_path = scored_features[2] / "train.pt"
    data = torch.load(score_path, weights_only=True)
    if score_case == "large":
        data["scores"].fill_(2e38)
    else:
        data["scores"].requires_grad_(True)
    torch.save(data, score_path)

    output = tmp_path / "run"
    command = training_command(runner, scored_features, output, epochs=2)
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr

    checkpoints = (
        sorted(output.glob("distilled-*.pt")) if runner == "embedding" else list(output.glob("*/delta.pt"))
    )
    assert len(checkpoints) == num_heads
    for path in checkpoints:
        checkpoint = torch.load(path, weights_only=True)
        parameters = checkpoint["state_dict"] if runner == "embedding" else checkpoint
        assert parameters
        assert all(parameter.isfinite().all() for parameter in parameters.values())
