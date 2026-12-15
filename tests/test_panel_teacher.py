"""Exercise panel distillation with the installed package."""

import json
from hashlib import sha256

import pytest
import torch
from test_cross_cli_workflow import snapshot_at, write_panel
from test_cross_context import run

from barnardia.train.encoders.cross.export import from_run, main
from barnardia.train.encoders.cross.panel_teacher import read_panel_scores
from barnardia.train.encoders.embedding.snapshot import snapshot_digest


def test_distill_panel_and_retry_after_mismatch(tmp_path):
    base, teacher, output = (tmp_path / name for name in ("base", "teacher", "run"))
    train, valid = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    snapshot_at(base, "bert")
    write_panel(train, "training query")
    write_panel(valid, "validation query")

    args = ("--model", base, "--train-panel", train)
    result = run("barnardia.train.encoders.cross.teacher", *args, "--output", teacher)
    assert result.returncode == 0, result.stderr

    command = (
        "barnardia",
        "train",
        "cross",
        *args,
        "--validation-panel",
        valid,
        "--teacher",
        teacher,
        "--modes",
        "distilled",
        "--output",
        output,
        "--epochs",
        "1",
        "--seeds",
        "42",
    )
    original = train.read_bytes()
    row = json.loads(original)
    row["candidates"].reverse()
    train.write_text(json.dumps(row) + "\n")

    failure = run(*command)
    assert failure.returncode != 0
    assert "does not match" in failure.stderr
    assert not output.exists()

    train.write_bytes(original)
    result = run(*command)
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "training.json").read_bytes())
    assert report["teacher"]["panel_sha256"] == sha256(original).hexdigest()
    assert set(report["arms"]) == {"listwise-distilled", "setwise-distilled"}

    exported = tmp_path / "exported"
    export = (
        "barnardia",
        "train",
        "export-cross",
        "--training",
        output,
        "--arm",
        "listwise-distilled",
        "--seed",
        "42",
        "--output",
        exported,
    )
    metadata = output / "training.json"
    metadata.write_text(json.dumps({**report, "max_length": 12}))
    failure = run(*export)
    assert failure.returncode != 0
    assert "effective length" in failure.stderr
    assert not exported.exists()

    metadata.write_text(json.dumps(report))
    success = run(*export)
    assert success.returncode == 0, success.stderr


@pytest.mark.parametrize("scores", [torch.ones(2, 3), torch.ones(1, 3).long(), torch.full((1, 3), torch.nan)])
def test_invalid_panel_scores(tmp_path, scores):
    path = tmp_path / "train.pt"
    torch.save(scores, path)
    metadata = dict(
        format="panel-v1",
        panel_sha256="a" * 64,
        max_length=128,
        model_sha256="b" * 64,
        scores_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="invalid teacher scores"):
        read_panel_scores(tmp_path, "a" * 64, torch.Size((1, 3)))

    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="digest"):
        read_panel_scores(tmp_path, "a" * 64, torch.Size((1, 3)))


def test_select_seed_preserves_pair_limit(tmp_path):
    snapshot_at(tmp_path / "base", "bert")
    first = {"seed": 0, "checkpoint": "zero/delta.pt"}
    second = {"seed": 1, "checkpoint": "one/delta.pt"}
    report = {
        "base": str(tmp_path / "base"),
        "max_length": 12,
        "arms": {"a": {"chosen": second, "runs": [first, second]}},
    }
    report["base_sha256"] = snapshot_digest(tmp_path / "base")
    (tmp_path / "training.json").write_text(json.dumps(report))

    assert from_run(tmp_path, None, None)[1] == tmp_path / "one/delta.pt"
    assert from_run(tmp_path, None, "a", 0)[1:] == (tmp_path / "zero/delta.pt", 12)
    with pytest.raises(ValueError, match="expected one run"):
        from_run(tmp_path, None, "a", 2)


@pytest.mark.parametrize("length", [None, False, 0, 1, 12.0, "12"])
@pytest.mark.parametrize("seed", [None, 42])
def test_invalid_report_length_fails_before_export(tmp_path, length, seed):
    report = {"arms": {"a": {}}, "max_length": length}
    (tmp_path / "training.json").write_text(json.dumps(report))

    with pytest.raises(ValueError, match="invalid effective length"):
        from_run(tmp_path, None, "a", seed)


@pytest.mark.parametrize("bad_seed", [True, 1.0, "1", None])
@pytest.mark.parametrize("requested", [None, 1])
def test_report_requires_integer_seed(tmp_path, bad_seed, requested):
    run_info = {"seed": bad_seed, "checkpoint": "other/delta.pt"}
    arm = {"chosen": run_info, "runs": [run_info]}
    report = {"base": str(tmp_path), "arms": {"a": arm}, "max_length": 12}
    (tmp_path / "training.json").write_text(json.dumps(report))

    with pytest.raises(ValueError, match="invalid seed"):
        from_run(tmp_path, None, "a", requested)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_sha256", "z" * 64),
        ("model_sha256", ["a"] * 64),
        ("max_length", 1),
        ("max_length", True),
    ],
)
def test_reject_invalid_legacy_teacher_metadata(tmp_path, field, value):
    metadata = dict(format="panel-v1", panel_sha256="a" * 64, model_sha256="b" * 64, max_length=128)
    metadata[field] = value
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="teacher metadata"):
        read_panel_scores(tmp_path, "a" * 64, torch.Size((1, 3)))


@pytest.mark.parametrize(("field", "value"), [("model_sha256", "c" * 64), ("max_length", 64)])
def test_detect_relabelled_teacher_scores(tmp_path, field, value):
    path = tmp_path / "train.pt"
    metadata = dict(format="panel-v2", panel_sha256="a" * 64, model_sha256="b" * 64, max_length=128)
    torch.save({"metadata": metadata, "scores": torch.ones(1, 3)}, path)
    metadata["scores_sha256"] = sha256(path.read_bytes()).hexdigest()
    metadata[field] = value
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="teacher provenance"):
        read_panel_scores(tmp_path, "a" * 64, torch.Size((1, 3)))


@pytest.mark.parametrize("runs", [[None], [42], ["invalid"], {}, None])
def test_malformed_run_is_a_cli_usage_error(tmp_path, runs, capsys):

    report = {"base": str(tmp_path), "max_length": 12, "arms": {"a": {"runs": runs}}}
    (tmp_path / "training.json").write_text(json.dumps(report))
    output = tmp_path / "export"

    with pytest.raises(SystemExit) as exc:
        main(["--training", str(tmp_path), "--seed", "1", "--output", str(output)])
    assert exc.value.code == 2
    assert "invalid seed" in capsys.readouterr().err
    assert not output.exists()
