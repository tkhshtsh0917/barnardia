"""Exercise pair limits through the installed research commands."""

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from test_teacher_scores import teacher_inputs as teacher_inputs
from transformers import AutoConfig, AutoModelForSequenceClassification


def save_classifier(snapshot: Path, limit: int) -> None:
    config = AutoConfig.from_pretrained(snapshot, max_position_embeddings=limit)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(snapshot)


def lengthen_passages(features: Path) -> None:
    sources = json.loads((features / "metadata.json").read_text())["sources"]
    for path in sources.values():
        table = pq.read_table(path)
        column = table.schema.get_field_index("text")
        pq.write_table(table.set_column(column, "text", pa.array(["candidate " * 56] * len(table))), path)


def run(module: str, *args: str | Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-m", module, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cross_training_caps_pairs_before_training(tmp_path: Path, teacher_inputs: tuple[Path, Path]) -> None:
    snapshot, features = teacher_inputs
    lengthen_passages(features)
    output = tmp_path / "training"
    command = (
        "barnardia.train.encoders.cross.train",
        "--model",
        snapshot,
        "--features",
        features,
        "--output",
        output,
        "--epochs",
        "1",
        "--seeds",
        "42",
        "--objectives",
        "listwise",
        "--modes",
        "supervised",
    )
    save_classifier(snapshot, 4)
    failed = run(*command)
    assert failed.returncode != 0
    assert not output.exists()
    assert "at least one token for query and document each" in failed.stderr

    save_classifier(snapshot, 8)
    result = run(*command)
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "training.json").read_text())
    assert report["max_length"] == 8
    assert report["requested_max_length"] == 256
    assert (output / report["arms"]["listwise-supervised"]["chosen"]["checkpoint"]).is_file()


def test_cross_comparison_caps_each_model_with_legacy_report(
    tmp_path: Path, teacher_inputs: tuple[Path, Path]
) -> None:
    snapshot, features = teacher_inputs
    lengthen_passages(features)
    save_classifier(snapshot, 8)
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    for tokenizer_file in snapshot.glob("tokenizer*"):
        (teacher / tokenizer_file.name).write_bytes(tokenizer_file.read_bytes())
    save_classifier(snapshot, 8)
    config = AutoConfig.from_pretrained(snapshot, max_position_embeddings=12)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(teacher)
    training = tmp_path / "training"
    training.mkdir()
    (training / "training.json").write_text(
        json.dumps({"base": str(snapshot), "max_length": 256, "arms": {}})
    )
    output = tmp_path / "evaluation"
    result = run(
        "barnardia.bench.cross_encoder",
        "--training",
        training,
        "--matched",
        features,
        "--unseen",
        features,
        "--teacher-model",
        teacher,
        "--output",
        output,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "evaluation.json").read_text())
    assert report["effective_max_lengths"] == {"tiny_base": 8, "teacher_310m": 12}
    assert set(report["panels"]["matched_test"]) == {"tiny_base", "teacher_310m"}
