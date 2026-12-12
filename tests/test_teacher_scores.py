"""Check teacher score generation through the installed CLI."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from test_installed_workflow import make_snapshot
from test_jqara import write_judged_windows
from transformers import AutoConfig, AutoModelForSequenceClassification


def test_teacher_requires_complete_model_before_writing_scores(tmp_path: Path) -> None:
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

    output = tmp_path / "scores"
    command = [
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
    incomplete = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False
    )
    assert incomplete.returncode != 0
    assert "missing inference weights: classifier.bias, classifier.weight" in incomplete.stderr
    assert not output.exists()

    AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)
    subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60, check=True)

    assert (output / "metadata.json").is_file()
    for name, split in (("train", "dev"), ("validation", "dev"), ("test", "test")):
        result = torch.load(output / f"{name}.pt", weights_only=True)
        assert result["qids"] == [f"{split}-0"]
        assert result["doc_ids"] == [[2, 0, 1]]
        assert result["scores"].shape == (1, 3)
        assert result["scores"].isfinite().all()
