"""Exercise the installed comparison CLI with ranked and scored artifacts."""

import hashlib
import json
from pathlib import Path

import pytest

from barnardia.cli import main


@pytest.fixture
def comparison(tmp_path: Path) -> tuple:
    docs = [
        {"id": key, "text": str(key), "gain": gain} for key, gain in [(1, 0), ("1", 1), ("c", 1), ("d", 0)]
    ]
    rows = [{"id": "q", "query": "query", "candidates": docs}]
    panel = tmp_path / "questions.jsonl"
    panel.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    common = {"panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(), "device": "cpu"}
    baseline = {
        **common,
        "kind": "local",
        "shortlist": 3,
        "cross_encoder": "model",
        "rows": [
            {"id": "q", "seconds": 0.001, "result": {"ids": [1, "1"], "complete": True}, "scored_pairs": 7}
        ],
    }
    candidate = {
        **common,
        "kind": "cross",
        "model_id": "model",
        "rows": [{"id": "q", "seconds": 0.002, "ids": [1, "1", "c", "d"], "scores": {"score": [1, 3, 2, 0]}}],
    }
    return panel, baseline, candidate


def run(tmp_path: Path, panel: Path, baseline: dict, candidate: dict, *extra: str) -> None:
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    before.write_text(json.dumps(baseline), encoding="utf-8")
    after.write_text(json.dumps(candidate), encoding="utf-8")
    main(
        [
            "bench",
            "--kind",
            "compare",
            "--baseline",
            str(before),
            "--candidate",
            str(after),
            "--cutoff",
            "2",
            "--samples",
            "100",
            str(panel),
            *extra,
        ]
    )


def test_compares_legacy_results_and_recovers_shortlist(comparison, tmp_path: Path, capsys) -> None:
    panel, baseline, candidate = comparison
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps(candidate), encoding="utf-8")
    run(tmp_path, panel, baseline, candidate, "--baseline-first", str(prior))
    result = json.loads(capsys.readouterr().out)
    before = result["rows"][0]["baseline"]

    assert before["mrr"] == 0.5
    assert before["recall"] == 0.5
    assert before["shortlist_recall"] == 1.0
    assert before["ndcg_ceiling"] == 1.0
    assert before["shortlist_loss"] + before["top_k_membership_loss"] + before[
        "top_k_order_loss"
    ] == pytest.approx(1 - before["ndcg"])
    assert result["baseline"]["scored_pairs"] == {"mean": 7, "queries": 1}
    assert result["candidate"]["scored_pairs"] == {"mean": None, "queries": 0}
    assert result["paired_ndcg"]["wins"] == 1
    assert result["paired_ndcg"]["interval_95"] is None


def test_counts_fallback_and_tracks_reported_lower_bound(comparison, tmp_path: Path, capsys) -> None:
    panel, baseline, candidate = comparison
    row = baseline["rows"][0]
    row["result"] = {"ids": [1], "complete": False}
    row["usage_summary"] = {"known_total_tokens": 7, "unknown_total_attempts": 2, "unknown_send_calls": 1}
    run(tmp_path, panel, baseline, candidate)
    result = json.loads(capsys.readouterr().out)["baseline"]

    assert result["complete_queries"] == 0
    assert result["metrics"]["ndcg"] == {"mean": 0.0, "queries": 1}
    assert result["metrics"]["shortlist_recall"]["queries"] == 0
    assert result["usage"]["known_total_tokens"] == 7
    assert result["usage"]["unknown_total_attempts"] == 2


@pytest.mark.parametrize(
    "case", ["panel hash", "question", "candidate order", "outside panel", "short output"]
)
def test_rejects_mismatched_or_invalid_report(case: str, comparison, tmp_path: Path, capsys) -> None:
    panel, baseline, candidate = comparison
    if case == "panel hash":
        candidate["panel_sha256"] = "wrong"
    elif case == "question":
        candidate["rows"][0]["id"] = "different"
    elif case == "candidate order":
        candidate["rows"][0]["ids"].reverse()
    elif case == "outside panel":
        baseline["rows"][0]["result"]["ids"][0] = "unknown"
    else:
        baseline["rows"][0]["result"]["ids"].pop()

    with pytest.raises(SystemExit) as error:
        run(tmp_path, panel, baseline, candidate)

    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_losses_require_fully_judged_candidates(comparison, tmp_path: Path, capsys) -> None:
    panel, baseline, candidate = comparison
    row = json.loads(panel.read_text())
    row["candidates"][-1]["gain"] = None
    panel.write_text(json.dumps(row) + "\n", encoding="utf-8")
    baseline["panel_sha256"] = candidate["panel_sha256"] = hashlib.sha256(panel.read_bytes()).hexdigest()
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps(candidate), encoding="utf-8")
    run(tmp_path, panel, baseline, candidate, "--baseline-first", str(prior))
    result = json.loads(capsys.readouterr().out)["baseline"]["metrics"]
    assert result["shortlist_recall"] == {"mean": 1.0, "queries": 1}
    assert result["shortlist_loss"] == {"mean": None, "queries": 0}
