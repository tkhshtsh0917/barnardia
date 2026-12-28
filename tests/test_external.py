"""Import external runs and compare them with the installed CLI and annotation helper."""

from __future__ import annotations

import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

import pytest

from barnardia.bench.annotation import JudgmentSession
from barnardia.bench.compare import main
from barnardia.bench.external import write_external_report


@pytest.fixture
def panel(tmp_path: Path) -> Path:
    docs = [dict(id=i, text=str(i), gain=g) for i, g in [(1, 0), ("1", 1), ("山", None)]]
    rows = [dict(id=q, query=str(q), candidates=docs, split="train") for q in (7, "7")]

    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return panel


def save(panel: Path, name: str, rows: Iterable[dict], **overrides: object) -> Path:
    options = dict(
        panel_sha256=sha256(panel.read_bytes()).hexdigest(),
        model="engine",
        revision="one",
        preprocessing="pair",
        max_tokens=256,
    )
    output = panel.parent / name

    write_external_report(panel, iter(rows), output, **(options | overrides))
    return output


def compare(panel: Path, left: Path, right: Path, k: int) -> dict:
    output = panel.parent / "comparison"
    main(
        [
            "--kind",
            "compare",
            "--headroom",
            "--cutoff",
            str(k),
            "--baseline",
            str(left),
            "--candidate",
            str(right),
            "--output",
            str(output),
            str(panel),
        ]
    )
    return json.loads(output.read_bytes())


def test_realign_scores_and_compare_partial_rankings(panel: Path) -> None:
    scores = [dict(id="山", score=-1), dict(id="1", score=2), dict(id=1, score=2)]
    left = save(panel, "left", [dict(id=q, scores=scores) for q in ("7", 7)])
    rows = [
        dict(id="7", ids=[], complete=False, reason="timeout", seconds=0.3),
        dict(id=7, ids=["1", 1], complete=True, seconds=0.1),
    ]
    right = save(panel, "right", rows, timing_scope="end to end")
    result = compare(panel, left, right, 2)

    assert [row["id"] for row in result["rows"]] == [7, "7"]
    assert result["baseline"]["latency_ms"] is None
    assert result["baseline"]["metrics"]["mrr"]["mean"] == 0.5
    assert result["candidate"]["metrics"]["mrr"]["mean"] == 0.5
    assert result["candidate"]["complete_queries"] == 1
    assert result["candidate"]["latency_ms"]["p95"] == 300
    assert result["candidate"]["metadata"]["timing_scope"] == "end to end"
    assert result["candidate"]["metadata"]["revision"] == "one"
    assert json.loads(right.read_bytes())["rows"][1]["result"]["reason"] == "timeout"


def test_cutoff_and_session(panel: Path) -> None:
    left = save(panel, "left", [dict(id=q, ids=["山", "1"], complete=True) for q in (7, "7")])
    tasks = JudgmentSession(panel, left, left, cutoff=2).next_batch()

    assert sorted(t["text"] for t in tasks) == ["山", "山"]
    with pytest.raises(ValueError, match="cutoff"):
        JudgmentSession(panel, left, left, cutoff=3)


@pytest.mark.parametrize(
    "bad",
    [
        {"scores": []},
        {"scores": [{"id": 1, "score": 1}] * 3},
        {"scores": None},
        {"ids": ["1", "1"], "complete": True},
        {"ids": [True], "complete": True},
        {"ids": ["outside"], "complete": True},
        {"ids": [], "complete": True},
        {"ids": [1], "complete": 1},
        {"ids": [], "complete": False},
        {"ids": [], "complete": False, "reason": " "},
        {"ids": [1], "complete": True, "seconds": 0.0},
    ],
)
def test_bad_record_does_not_publish(panel: Path, bad: dict) -> None:
    with pytest.raises(ValueError, match="expected|duplicate|requires|cover"):
        save(panel, "bad", [dict(id=q, **bad) for q in (7, "7")])

    assert not (panel.parent / "bad").exists()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, None, 10**400])
def test_invalid_score(panel: Path, bad: object) -> None:
    scores = [dict(id=k, score=bad) for k in ("1", 1, "山")]

    with pytest.raises(ValueError, match="finite"):
        save(panel, "scores", [dict(id=q, scores=scores) for q in (7, "7")])


def test_reject_inconsistent_runs_and_preserve_files(panel: Path) -> None:
    rows = [dict(id=q, ids=[1], complete=True) for q in (7, "7")]
    for invalid in [rows[:1], rows * 2, rows + [dict(id=True)], [rows[0], dict(id="7", scores=[])]]:
        with pytest.raises(ValueError, match="IDs|duplicate|expected"):
            save(panel, "out", invalid)

    for settings in [
        dict(panel_sha256="wrong"),
        dict(timing_scope="online"),
        dict(max_tokens=False),
        dict(revision=" "),
        dict(model="\ud800"),
    ]:
        with pytest.raises(ValueError, match="fingerprint|expected"):
            save(panel, "out", rows, **settings)

    dest = save(panel, "out", rows)
    saved = dest.read_bytes()
    with pytest.raises(FileExistsError):
        save(panel, "out", rows, model="other")
    assert dest.read_bytes() == saved


def test_no_implicit_missing_time_for_legacy_or_measured_runs(panel: Path) -> None:
    path = save(panel, "run", [dict(id=q, ids=[1], complete=True) for q in (7, "7")])
    report = json.loads(path.read_bytes())

    for settings in [dict(kind="local"), dict(timing_scope="model")]:
        path.write_text(json.dumps(report | settings), encoding="utf-8")
        with pytest.raises(ValueError, match="latency"):
            JudgmentSession(panel, path, path, cutoff=1)


@pytest.mark.parametrize("mode", ["ids", "scores"])
def test_iterator_reusing_row_and_candidate_buffers(panel: Path, mode: str) -> None:
    def rankings():
        items = [{"id": key, "score": i} for i, key in enumerate((1, "1", "山"))]
        row = {"scores": items} if mode == "scores" else {"ids": ["1", 1], "complete": True}

        row["id"] = "7"
        yield row

        row["id"] = 7
        if mode == "scores":
            items[0]["score"] = 3
        else:
            row["ids"].reverse()
        yield row

    path = save(panel, mode, rankings())
    first, second = json.loads(path.read_bytes())["rows"]
    assert [first["id"], second["id"]] == [7, "7"]
    if mode == "scores":
        assert first["scores"]["score"] == [3, 1, 2]
        assert second["scores"]["score"] == [0, 1, 2]
    else:
        assert first["result"]["ids"] == [1, "1"]
        assert second["result"]["ids"] == ["1", 1]


def test_duration_must_allow_millisecond_summary(panel: Path) -> None:
    rows = [dict(id=q, ids=[1], complete=True, seconds=1e306) for q in (7, "7")]
    with pytest.raises(ValueError, match="duration"):
        save(panel, "overflow", rows, timing_scope="model")

    assert not (panel.parent / "overflow").exists()


@pytest.mark.parametrize(("question", "document"), [("\ud800", "d"), ("q", "\udcff"), ("𠮷", "🌸")])
@pytest.mark.parametrize("mode", ["ids", "scores"])
def test_unicode_ids_must_survive_comparison(panel: Path, question: str, document: str, mode: str) -> None:
    docs = [dict(id=document, text="answer", gain=1)]
    panel.write_text(json.dumps(dict(id=question, query="question", candidates=docs)))
    row = dict(id=question, ids=[document], complete=True)
    if mode == "scores":
        row = dict(id=question, scores=[dict(id=document, score=0.9)])

    if document == "🌸":
        path = save(panel, mode, [row])
        result = compare(panel, path, path, 1)
        assert result["rows"][0]["id"] == question
        assert result["paired_ndcg"]["ties"] == 1
    else:
        with pytest.raises(ValueError, match="UTF-8"):
            save(panel, mode, [row])
        assert not (panel.parent / mode).exists()


def assert_invalid_report(panel: Path, path: Path) -> None:
    with pytest.raises(ValueError, match="expected|unexpected"):
        JudgmentSession(panel, path, path, cutoff=1)
    with pytest.raises(SystemExit) as error:
        compare(panel, path, path, 1)
    assert error.value.code == 2
    assert not (panel.parent / "comparison").exists()


@pytest.mark.parametrize("reason", [None, "", "  ", 0, "\ud800"])
def test_external_reader_requires_a_valid_failure_reason(panel: Path, reason: object) -> None:
    rows = [dict(id=q, ids=[], complete=False, reason="timeout") for q in (7, "7")]
    path = save(panel, "partial", rows)
    report = json.loads(path.read_bytes())
    result = report["rows"][1]["result"]
    if reason is None:
        del result["reason"]
    else:
        result["reason"] = reason
    path.write_text(json.dumps(report))

    assert_invalid_report(panel, path)


@pytest.mark.parametrize("mode", ["ranking-first", "scores-first", "both"])
def test_external_reader_rejects_mixed_rows(panel: Path, mode: str) -> None:
    path = save(panel, "ordered", [dict(id=q, ids=[1], complete=True) for q in (7, "7")])
    report = json.loads(path.read_bytes())
    row = report["rows"][0 if mode == "scores-first" else 1]
    if mode != "both":
        del row["result"]
    row.update(ids=[1, "1", "山"], scores={"score": [0.1, 0.3, 0.2]})
    path.write_text(json.dumps(report))

    assert_invalid_report(panel, path)


def test_legacy_partial_report_needs_no_reason(panel: Path) -> None:
    rows = [dict(id=q, ids=[], complete=False, reason="timeout", seconds=0.1) for q in (7, "7")]
    path = save(panel, "legacy", rows, timing_scope="server")
    report = json.loads(path.read_bytes())
    report["kind"] = "endpoint"
    for row in report["rows"]:
        del row["result"]["reason"]
    path.write_text(json.dumps(report))

    assert JudgmentSession(panel, path, path, cutoff=1).next_batch() == []
    assert compare(panel, path, path, 1)["candidate"]["complete_queries"] == 0


@pytest.mark.parametrize("edit", ["shortlist", "nested-id", "overflow", "non-record"])
def test_reader_rejects_unsupported_external_fields_and_values(panel: Path, edit: str) -> None:
    scores = [dict(id=k, score=1) for k in (1, "1", "山")]
    row = dict(scores=scores) if edit == "overflow" else dict(ids=[1], complete=True)
    path = save(panel, "report", [dict(id=q, **row) for q in (7, "7")])
    report = json.loads(path.read_bytes())

    if edit == "shortlist":
        report["shortlist"] = 1
    elif edit == "nested-id":
        report["rows"][0]["result"]["ids"] = [[]]
    elif edit == "overflow":
        report["rows"][0]["scores"]["score"][0] = 10**400
    else:
        report["rows"][0] = None

    path.write_text(json.dumps(report))
    assert_invalid_report(panel, path)
