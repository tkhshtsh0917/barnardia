"""Exercise blind annotation with two saved rankings and typed identifiers."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from barnardia.bench.annotation import JudgmentSession
from barnardia.bench.judgments import supplement
from barnardia.train.features.panels import load_panel


def inputs(root: Path, *, split: str = "train") -> tuple[Path, Path, Path]:
    panel, left, right = (root / name for name in ("panel", "left", "right"))
    docs = [dict(id=i, text=t, gain=g) for i, t, g in [(1, "赤", None), ("1", "青", None), (2, "白", 0)]]
    row = dict(id=42, query="色🌸", candidates=docs, split=split)
    panel.write_bytes(json.dumps(row, ensure_ascii=False).encode())
    digest = sha256(panel.read_bytes()).hexdigest()

    for path, ids in [(left, [1, "1", 2]), (right, ["1", 1, 2])]:
        result = dict(ids=ids, complete=True)
        scores = [dict(id=42, seconds=0.1, result=result)]
        path.write_bytes(json.dumps(dict(rows=scores, panel_sha256=digest)).encode())
    return panel, left, right


def test_resume_and_supplement(tmp_path: Path) -> None:
    paths = inputs(tmp_path)
    old = [p.read_bytes() for p in paths]
    tasks = JudgmentSession(*paths, cutoff=3).next_batch()
    assert {t["text"] for t in tasks} == {"赤", "青"}
    assert all(set(t) == {"query", "text", "criterion", "key"} for t in tasks)

    ledger = tmp_path / "ledger"
    ledger.write_bytes(json.dumps([{**t, "gain": int(t["text"] == "青")} for t in tasks]).encode())
    session = JudgmentSession(*paths, cutoff=3, answers=ledger)
    assert not session.next_batch()

    path = tmp_path / "add"
    path.write_bytes(json.dumps(session.judgments()).encode())
    rows, _ = supplement(path, *load_panel(paths[0]))
    assert [d["gain"] for d in rows[0]["candidates"]] == [0, 1, 0]
    assert [p.read_bytes() for p in paths] == old


def test_deferred_blocks_repeat(tmp_path: Path) -> None:
    panel, left, _ = inputs(tmp_path)
    args = (panel, left, left)
    (task,) = JudgmentSession(*args, cutoff=3).next_batch()
    ledger = tmp_path / "answers"
    ledger.write_bytes(json.dumps([dict(task, gain=None)]).encode())

    session = JudgmentSession(*args, cutoff=3, answers=ledger)
    assert not session.next_batch()
    assert not session.judgments()["judgments"]


@pytest.mark.parametrize(
    "change", [{"text": "別"}, {"query": "?"}, {"criterion": "other"}, {"key": "x"}, {"gain": True}]
)
def test_modified_task(tmp_path: Path, change: dict) -> None:
    paths = inputs(tmp_path)
    task = JudgmentSession(*paths, cutoff=3).next_batch()[0]
    answers = tmp_path / "ledger"
    answers.write_bytes(json.dumps([{**task, "gain": 1, **change}]).encode())

    with pytest.raises(ValueError, match="modified|unknown|integer"):
        JudgmentSession(*paths, cutoff=3, answers=answers)


def test_duplicate_or_stale(tmp_path: Path) -> None:
    paths = inputs(tmp_path)
    task = JudgmentSession(*paths, cutoff=3).next_batch()[0]
    answers = tmp_path / "ledger"
    answers.write_bytes(json.dumps([dict(task, gain=0)] * 2).encode())
    with pytest.raises(ValueError, match="repeated"):
        JudgmentSession(*paths, cutoff=3, answers=answers)

    inputs(tmp_path, split="test")
    with pytest.raises(ValueError, match="unknown"):
        JudgmentSession(*paths, cutoff=3, answers=answers)


@pytest.mark.parametrize("first", [0, 1])
def test_finish_training_window(tmp_path: Path, first: int) -> None:
    panel, left, _ = inputs(tmp_path)
    args = (panel, left, left)
    (task,) = JudgmentSession(*args, cutoff=3).next_batch()
    ledger = tmp_path / "answers"
    records = [dict(task, gain=first)]
    ledger.write_bytes(json.dumps(records).encode())

    session = JudgmentSession(*args, cutoff=3, answers=ledger)
    assert session.training_windows(3) == ([], {"unjudged": 1})
    assert len(session.training_batch(3, protect=0, seed=1)) == 1 - first
    (other,) = session.training_batch(3, protect=1, seed=1)
    ledger.write_bytes(json.dumps([*records, dict(other, gain=1 - first)]).encode())

    updated = JudgmentSession(*args, cutoff=3, answers=ledger)
    windows, skipped = updated.training_windows(3)
    assert not skipped
    assert [(d["id"], d["gain"]) for d in windows[0]["candidates"]] == [(1, first), ("1", 1 - first), (2, 0)]
    assert not updated.training_batch(3, protect=1, seed=1)


def test_no_training_without_split(tmp_path: Path) -> None:
    session = JudgmentSession(*inputs(tmp_path, split="dev"), cutoff=3)
    with pytest.raises(ValueError, match="split=train"):
        session.training_windows(3)
    with pytest.raises(ValueError, match="split=train"):
        session.training_batch(3, protect=0, seed=1)


@pytest.mark.parametrize(("gain", "reason"), [(0, "all_negative"), (1, "all_positive"), (None, "unjudged")])
def test_skips_without_known_contrast(tmp_path: Path, gain: int | None, reason: str) -> None:
    panel, left, right = inputs(tmp_path)
    row = json.loads(panel.read_bytes())
    for doc in row["candidates"]:
        doc["gain"] = gain
    panel.write_bytes(json.dumps(row).encode())
    for path in (left, right):
        report = json.loads(path.read_bytes())
        report["panel_sha256"] = sha256(panel.read_bytes()).hexdigest()
        path.write_bytes(json.dumps(report).encode())

    session = JudgmentSession(panel, left, right, cutoff=3)
    assert session.training_windows(3) == ([], {reason: 1})


def test_fallback_and_invalid_limits(tmp_path: Path) -> None:
    panel, left, right = inputs(tmp_path)
    report = json.loads(left.read_bytes())
    report["rows"][0]["result"]["complete"] = False
    left.write_bytes(json.dumps(report).encode())

    session = JudgmentSession(panel, left, right, cutoff=3)
    assert session.training_windows(3) == ([], {"short_or_incomplete": 1})
    assert session.training_batch(3, protect=1, seed=21) == []
    with pytest.raises(ValueError, match="width"):
        session.training_windows(4)
    with pytest.raises(ValueError, match="protect"):
        session.training_batch(3, protect=True, seed=0)
    with pytest.raises(ValueError, match="cutoff"):
        JudgmentSession(panel, left, right, cutoff=True)


def test_refuses_duplicate_fields_and_known_documents(tmp_path: Path) -> None:
    paths = inputs(tmp_path)
    ledger = tmp_path / "ledger"
    ledger.write_bytes(b'[{"gain": 0, "gain": 1}]')
    with pytest.raises(ValueError, match="duplicate field"):
        JudgmentSession(*paths, cutoff=3, answers=ledger)

    digest = sha256(paths[0].read_bytes()).hexdigest()
    key = sha256(json.dumps([digest, 42, 2]).encode()).hexdigest()
    known = dict(key=key, query="色🌸", text="白", criterion="gain", gain=1)
    ledger.write_bytes(json.dumps([known]).encode())
    with pytest.raises(ValueError, match="already judged"):
        JudgmentSession(*paths, cutoff=3, answers=ledger)


def test_training_can_collect_leader_after_headroom_stops(tmp_path: Path) -> None:
    panel, left, right = inputs(tmp_path)
    paths = (panel, left, left)
    session = JudgmentSession(*paths, cutoff=3)
    (leader,) = session.next_batch()
    assert session.training_batch(3, protect=1, seed=21) == [leader]

    ledger = tmp_path / "answers"
    tail = next(t for t in JudgmentSession(panel, left, right, cutoff=3).next_batch() if t["text"] == "青")
    records = [dict(tail, gain=0)]
    ledger.write_bytes(json.dumps(records).encode())
    session = JudgmentSession(*paths, cutoff=3, answers=ledger)
    assert not session.next_batch()
    assert session.training_batch(3, protect=1, seed=21) == [leader]

    for gain in (None, 1):
        ledger.write_bytes(json.dumps([*records, dict(leader, gain=gain)]).encode())
        updated = JudgmentSession(*paths, cutoff=3, answers=ledger)
        assert not updated.training_batch(3, protect=1, seed=21)
        windows, _ = updated.training_windows(3)
        assert len(windows) == int(gain is not None)
