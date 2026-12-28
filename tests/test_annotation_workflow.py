"""Check that labels used for comparison also work with the training and export commands."""

import json
from pathlib import Path

import pytest
from test_annotation import inputs
from test_cross_cli_workflow import snapshot_at, write_panel

from barnardia.bench.annotation import JudgmentSession
from barnardia.cli import main
from barnardia.rerank.scorers import cross_scorer
from barnardia.train.encoders.cross.export import from_run


def reviewed_session(root: Path) -> JudgmentSession:
    panel, left, right = inputs(root)
    session = JudgmentSession(panel, left, right, cutoff=3)
    ledger = root / "ledger"
    votes = [dict(t, gain=int(t["text"] == "青")) for t in session.next_batch()]
    ledger.write_bytes(json.dumps(votes).encode())

    return JudgmentSession(panel, left, right, cutoff=3, answers=ledger)


def test_replay_compare_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    session = reviewed_session(tmp_path)
    additions = tmp_path / "additions"
    additions.write_bytes(json.dumps(session.judgments()).encode())
    main(
        [
            "bench",
            "--kind",
            "compare",
            str(tmp_path / "panel"),
            "--baseline",
            str(tmp_path / "left"),
            "--candidate",
            str(tmp_path / "right"),
            "--samples",
            "100",
            "--cutoff",
            "3",
            "--headroom",
            "--judgments",
            str(additions),
        ]
    )

    result = json.loads(capsys.readouterr().out)
    assert result["judgments"]["applied"] == 2
    assert result["rows"][0]["baseline"]["mrr"] == 0.5
    assert result["rows"][0]["candidate"]["mrr"] == 1


def test_train_reviewed_windows_and_export(tmp_path: Path) -> None:
    session = reviewed_session(tmp_path)
    windows, _ = session.training_windows(3)
    train, validation, base, run = (tmp_path / name for name in ("train", "valid", "base", "run"))
    train.write_bytes(json.dumps(windows[0]).encode())
    request = write_panel(validation, "validation query")
    snapshot_at(base, "bert")

    main(
        [
            "train",
            "cross",
            "--model",
            str(base),
            "--train-panel",
            str(train),
            "--validation-panel",
            str(validation),
            "--set-size",
            "1",
            "--output",
            str(run),
            "--epochs",
            "1",
            "--seeds",
            "21",
        ]
    )
    for arm in ("listwise-supervised", "setwise-supervised"):
        output = tmp_path / arm
        main(["train", "export-cross", "--training", str(run), "--arm", arm, "--output", str(output)])
        _, checkpoint, limit = from_run(run, None, arm, None)
        before = cross_scorer(base, "cpu", checkpoint=checkpoint, max_length=limit)
        after = cross_scorer(output, "cpu")

        texts = [d["text"] for d in request["candidates"]]
        expected = before(request["query"], texts)["score"]
        assert after(request["query"], texts)["score"].tolist() == pytest.approx(expected.tolist())
