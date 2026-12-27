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


def first_stage(tmp_path: Path, report: dict) -> str:
    path = tmp_path / "prior.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return str(path)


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


def test_compares_results_and_recovers_verified_shortlist(comparison, tmp_path: Path, capsys) -> None:
    panel, baseline, candidate = comparison
    baseline["model_sha256"] = candidate["model_sha256"] = "a" * 64
    run(tmp_path, panel, baseline, candidate, "--baseline-first", first_stage(tmp_path, candidate))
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
    baseline["model_sha256"] = candidate["model_sha256"] = "a" * 64
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps(candidate), encoding="utf-8")
    run(tmp_path, panel, baseline, candidate, "--baseline-first", str(prior))
    result = json.loads(capsys.readouterr().out)["baseline"]["metrics"]
    assert result["shortlist_recall"] == {"mean": 1.0, "queries": 1}
    assert result["shortlist_loss"] == {"mean": None, "queries": 0}


def test_legacy_first_stage_cannot_supply_hidden_candidates(comparison, tmp_path, capsys) -> None:
    panel, baseline, candidate = comparison
    baseline["model_sha256"] = "a" * 64
    candidate.pop("kind")
    candidate["rows"][0]["scores"]["score"] = [1, 3, 0, 2]
    prior = first_stage(tmp_path, candidate)
    run(tmp_path, panel, baseline, candidate, "--baseline-first", prior)
    result = json.loads(capsys.readouterr().out)["baseline"]

    assert result["complete_queries"] == 1
    assert result["metrics"]["shortlist_recall"]["queries"] == 0
    assert result["metadata"]["first_stage"] == {
        "report_sha256": hashlib.sha256(Path(prior).read_bytes()).hexdigest(),
        "model_match": "name_and_device",
    }


def test_legacy_full_cascade_keeps_shortlist_metrics(comparison, tmp_path, capsys) -> None:
    panel, baseline, candidate = comparison
    baseline["rows"][0]["result"]["ids"].append("c")
    run(tmp_path, panel, baseline, candidate, "--baseline-first", first_stage(tmp_path, candidate))
    result = json.loads(capsys.readouterr().out)["baseline"]
    assert result["metrics"]["shortlist_recall"]["mean"] == 1.0
    assert result["metadata"]["shortlist_source"] == "cascade_ranking"


def test_rejects_embedding_as_first_stage(comparison, tmp_path) -> None:
    panel, baseline, candidate = comparison
    candidate["kind"] = "embedding"
    candidate["rows"][0]["scores"]["cosine"] = [0, 1, 2, 3]
    with pytest.raises(SystemExit, match="2"):
        run(tmp_path, panel, baseline, candidate, "--baseline-first", first_stage(tmp_path, candidate))


@pytest.mark.parametrize("invalid", ["unknown", True, "z" * 64, ""])
def test_rejects_matching_invalid_snapshot_hashes(invalid, comparison, tmp_path, capsys) -> None:
    panel, baseline, candidate = comparison
    baseline["model_sha256"] = candidate["model_sha256"] = invalid
    with pytest.raises(SystemExit, match="2"):
        run(tmp_path, panel, baseline, candidate, "--baseline-first", first_stage(tmp_path, candidate))
    assert "64-digit hexadecimal" in capsys.readouterr().err


def test_rejects_cutoff_past_legacy_failure_depth(comparison, tmp_path, capsys) -> None:
    panel, _, _ = comparison
    row = json.loads(panel.read_text())
    ids = [str(i) for i in range(12)]
    row["candidates"] = [{"id": i, "text": i, "gain": int(i == "11")} for i in ids]
    panel.write_text(json.dumps(row), encoding="utf-8")
    common = {"panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest()}
    baseline = {
        **common,
        "kind": "endpoint",
        "rows": [{"id": "q", "seconds": 0.1, "result": {"ids": ids[:10], "complete": False}}],
    }
    candidate = {
        **common,
        "rows": [{"id": "q", "seconds": 0.1, "ids": ids, "scores": {"score": list(range(12))}}],
    }
    with pytest.raises(SystemExit, match="2"):
        run(tmp_path, panel, baseline, candidate, "--cutoff", "12")
    assert "requested cutoff" in capsys.readouterr().err


@pytest.mark.parametrize("field", ["question", "scored candidate", "ranked candidate"])
def test_ids_match_by_value_and_type(field, comparison, tmp_path, capsys) -> None:
    panel, baseline, candidate = comparison
    row = json.loads(panel.read_text())
    row["id"] = 1
    panel.write_text(json.dumps(row), encoding="utf-8")
    baseline["panel_sha256"] = candidate["panel_sha256"] = hashlib.sha256(panel.read_bytes()).hexdigest()
    baseline["rows"][0]["id"] = candidate["rows"][0]["id"] = 1
    if field == "question":
        candidate["rows"][0]["id"] = True
    elif field == "scored candidate":
        candidate["rows"][0]["ids"][0] = True
    else:
        baseline["rows"][0]["result"]["ids"][0] = True

    with pytest.raises(SystemExit, match="2"):
        run(tmp_path, panel, baseline, candidate)
    assert field in capsys.readouterr().err


def test_records_the_selected_score_name(comparison, tmp_path, capsys) -> None:
    panel, _, candidate = comparison
    candidate["rows"][0]["scores"]["other"] = [3, 2, 1, 0]
    run(tmp_path, panel, candidate, candidate, "--baseline-method", "score", "--candidate-method", "other")
    result = json.loads(capsys.readouterr().out)
    assert result["baseline"]["metadata"]["score_method"] == "score"
    assert result["candidate"]["metadata"]["score_method"] == "other"
    assert result["baseline"]["metadata"]["report_sha256"] == result["candidate"]["metadata"]["report_sha256"]


@pytest.mark.parametrize("ids", ["ab", {"a": 1, "b": 2}])
def test_scored_ids_must_be_an_array(ids, comparison, tmp_path, capsys) -> None:
    panel, _, candidate = comparison
    row = json.loads(panel.read_text())
    row["candidates"] = [{"id": i, "text": i, "gain": int(i == "a")} for i in ("a", "b")]
    panel.write_text(json.dumps(row), encoding="utf-8")
    candidate["panel_sha256"] = hashlib.sha256(panel.read_bytes()).hexdigest()
    candidate["rows"][0].update(ids=ids, scores={"score": [1, 0]})
    with pytest.raises(SystemExit, match="2"):
        run(tmp_path, panel, candidate, candidate)
    assert "candidate IDs" in capsys.readouterr().err


def test_rejects_set_scores_as_plain_first_stage(comparison, tmp_path, capsys) -> None:
    panel, baseline, candidate = comparison
    candidate["set_head_sha256"] = "a" * 64

    with pytest.raises(SystemExit, match="2"):
        run(tmp_path, panel, baseline, candidate, "--baseline-first", first_stage(tmp_path, candidate))
    assert "standalone" in capsys.readouterr().err


@pytest.mark.parametrize("complete_list", [False, True])
def test_verified_shortlist_replays_retrieval_weight(comparison, tmp_path, capsys, complete_list):
    panel, baseline, candidate = comparison
    baseline["model_sha256"] = candidate["model_sha256"] = "a" * 64
    baseline["retrieval_weight"] = 0.25
    candidate["rows"][0]["scores"]["score"] = [1.0, 1.1, 1.2, 1.25]
    if not complete_list:
        candidate["rows"][0]["scores"]["score"] = [1.3, 1.2, 1, 1.1]
    if complete_list:
        baseline["rows"][0]["result"]["ids"] = ["c", 1, "1", "d"]

    run(tmp_path, panel, baseline, candidate, "--baseline-first", first_stage(tmp_path, candidate))
    result = json.loads(capsys.readouterr().out)

    assert result["rows"][0]["baseline"]["shortlist_recall"] == 1.0


@pytest.mark.parametrize("weight", [-1, True, "1", float("nan"), float("inf")])
def test_comparison_rejects_invalid_retrieval_weight(comparison, tmp_path, weight, capsys):
    panel, baseline, candidate = comparison
    baseline["retrieval_weight"] = weight
    with pytest.raises(SystemExit):
        run(tmp_path, panel, baseline, candidate)
    assert "retrieval weight" in capsys.readouterr().err


def test_opt_in_first_result_diagnostics(comparison, tmp_path: Path, capsys) -> None:
    panel, baseline, candidate = comparison
    run(tmp_path, panel, baseline, candidate)
    original = json.loads(capsys.readouterr().out)

    run(tmp_path, panel, baseline, candidate, "--diagnostics")
    report = json.loads(capsys.readouterr().out)
    assert report.pop("diagnostics") == {
        "first_changed_queries": 1,
        "first_outcomes": {"win": 1, "tie": 0, "loss": 0, "missing": 0, "unjudged": 0},
        "queries_with_unjudged_results": 0,
    }

    row = report["rows"][0]
    assert row.pop("diagnostics") == {
        "baseline_first": {"id": 1, "gain": 0},
        "candidate_first": {"id": "1", "gain": 1},
        "first_changed": True,
        "first_outcome": "win",
        "unjudged_ids": [],
        "ndcg_delta": row["candidate"]["ndcg"] - row["baseline"]["ndcg"],
    }
    assert report == original


def test_diagnostics_for_incomplete_local_result(comparison, tmp_path: Path, capsys) -> None:
    panel, baseline, candidate = comparison
    query = json.loads(panel.read_text())
    query["candidates"][1]["gain"] = None
    panel.write_text(json.dumps(query) + "\n", encoding="utf-8")

    baseline["panel_sha256"] = candidate["panel_sha256"] = hashlib.sha256(panel.read_bytes()).hexdigest()
    baseline["rows"][0]["result"] = {"ids": [], "complete": False}
    run(tmp_path, panel, baseline, candidate, "--diagnostics")

    detail = json.loads(capsys.readouterr().out)["rows"][0]["diagnostics"]
    assert detail["first_outcome"] == "missing"
    assert detail["unjudged_ids"] == ["1"]
    assert detail["candidate_first"] == {"id": "1", "gain": None}


@pytest.mark.parametrize("extra", [[], ["--diagnostics"]])
def test_headroom_is_opt_in_and_keeps_old_fields(comparison, tmp_path, capsys, extra):
    run(tmp_path, *comparison, *extra)
    original = json.loads(capsys.readouterr().out)

    run(tmp_path, *comparison, *extra, "--headroom")
    report = json.loads(capsys.readouterr().out)
    summary = report.pop("headroom")
    detail = report["rows"][0].pop("headroom")

    assert report == original
    assert summary["baseline"]["can_improve_lower"] == 1
    assert summary["candidate"]["can_improve_upper"] == 0
    assert detail["baseline"]["first_known_positive_rank"] == 2
    assert detail["candidate"]["positive_below_first"] is True


def test_headroom_for_empty_and_legacy_partial_judgments(comparison, tmp_path, capsys):
    panel, baseline, candidate = comparison
    query = json.loads(panel.read_text())
    query["candidates"][1]["gain"] = None
    query["candidates"][3]["gain"] = 1
    panel.write_text(json.dumps(query) + "\n", encoding="utf-8")
    baseline["panel_sha256"] = candidate["panel_sha256"] = hashlib.sha256(panel.read_bytes()).hexdigest()
    baseline["rows"][0]["result"] = {"ids": [], "complete": False}
    candidate.pop("kind")

    run(tmp_path, panel, baseline, candidate, "--headroom")
    report = json.loads(capsys.readouterr().out)
    row = report["rows"][0]

    assert report["headroom"]["baseline"]["empty"] == 1
    assert row["headroom"]["baseline"]["can_improve_upper"] is False
    assert row["candidate"]["known_positives"] == 2
    detail = row["headroom"]["candidate"]
    assert detail["known_positives"] == 1
    assert detail["unjudged_before_first_known_positive"] == 1
    assert detail["can_improve_lower"] is False
    assert detail["can_improve_upper"] is True


def test_blind_review(comparison, tmp_path, capsys):
    panel, before, after = comparison
    after["rows"][0]["scores"]["score"] = [1, 2, 3, 0]
    run(tmp_path, panel, before, after, "--review-only")
    (pair,) = json.loads(capsys.readouterr().out)
    assert set(pair) == {"key", "query", "texts"}
    assert sorted(pair["texts"]) == ["1", "c"]
    labels = tmp_path / "review.json"
    labels.write_text(
        json.dumps([dict(key=pair["key"], labels=["Y" if t == "c" else "U" for t in pair["texts"]])])
    )
    run(tmp_path, panel, before, after, "--review-labels", str(labels))
    review = json.loads(capsys.readouterr().out)["review"]
    assert review["delta"] == 1
    assert review["unknown_bounds"] == [0, 1]


def test_private_first_only_manifest(comparison, tmp_path, capsys):
    import os

    panel, before, after = comparison
    before["rows"][0]["result"]["ids"] = [1]
    after["rows"][0]["scores"]["score"] = [1, 2, 3, 0]
    path = tmp_path / "pairs.json"
    mask = os.umask(0o022)
    try:
        run(tmp_path, panel, before, after, "--cutoff", "1", "--review-only", "--output", str(path))
    finally:
        os.umask(mask)
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
    (pair,) = json.loads(path.read_bytes())
    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps([dict(key=pair["key"], labels=["Y" if s == "c" else "N" for s in pair["texts"]])])
    )
    run(tmp_path, panel, before, after, "--cutoff", "1", "--seed", "8", "--review-labels", str(labels))
    assert json.loads(capsys.readouterr().out)["review"]["wins"] == 1


def test_judgment_rank_tracks_the_returned_order(comparison, tmp_path, capsys):
    panel, baseline, candidate = comparison
    query = json.loads(panel.read_text())
    query["candidates"][1]["gain"] = None
    panel.write_text(json.dumps(query) + "\n", encoding="utf-8")
    baseline["panel_sha256"] = candidate["panel_sha256"] = hashlib.sha256(panel.read_bytes()).hexdigest()

    run(tmp_path, panel, baseline, candidate, "--headroom")
    detail = json.loads(capsys.readouterr().out)["rows"][0]["headroom"]

    assert detail["baseline"]["next_judgment_rank"] == 2
    assert detail["candidate"]["status"] == "unresolved"
    assert detail["candidate"]["next_judgment_rank"] == 1


@pytest.mark.parametrize("source", ["baseline", "candidate", "baseline-first", "candidate-first"])
def test_rejects_duplicate_report_fields(source, comparison, tmp_path: Path, capsys) -> None:
    panel, ranking, scores = comparison
    output = tmp_path / "comparison.json"
    args = ["bench", "--kind", "compare", str(panel), "--cutoff", "2", "--output", str(output)]

    for side in ("baseline", "candidate"):
        path = tmp_path / side
        raw = json.dumps(ranking)
        if side == source:
            raw = raw.replace('"ids":', r'"i\u0064s": ["1", 1], "ids":')
        path.write_text(raw)
        args.extend([f"--{side}", str(path)])

    if source.endswith("-first"):
        prior = tmp_path / "prior.json"
        prior.write_text(json.dumps(scores).replace('"score":', '"score": [0, 1, 2, 3], "score":'))
        args.extend([f"--{source}", str(prior)])

    with pytest.raises(SystemExit) as error:
        main(args)

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "duplicate field" in captured.err
    assert captured.out == ""
    assert not output.exists()


def test_rejects_duplicate_review_label_fields(comparison, tmp_path: Path, capsys) -> None:
    panel, baseline, candidate = comparison
    candidate["rows"][0]["scores"]["score"] = [1, 2, 3, 0]
    run(tmp_path, panel, baseline, candidate, "--review-only")
    (pair,) = json.loads(capsys.readouterr().out)

    labels = tmp_path / "labels.json"
    raw = json.dumps([{"key": pair["key"], "labels": ["Y", "N"]}])
    labels.write_text(raw.replace('"labels":', '"labels": ["N", "Y"], "labels":'))

    with pytest.raises(SystemExit) as error:
        run(tmp_path, panel, baseline, candidate, "--review-labels", str(labels))

    assert error.value.code == 2
    assert "duplicate field" in capsys.readouterr().err
