"""Exercise the offline recipe with a mix of report generations."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from barnardia.bench.compare import main
from barnardia.bench.external import write_external_report

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "benchmark_table.py"


def run(folder, *options, success=True):
    process = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "panel", "runs", "--cutoff", "2", *options],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == (0 if success else 2), process.stderr
    if not success:
        assert not process.stdout
        return process.stderr
    return process.stdout


@pytest.fixture
def reports(tmp_path):
    panel = tmp_path / "panel"
    questions = [
        dict(
            id=q,
            query="fruit",
            candidates=[dict(id=i, text=str(i), gain=int(q != 3 and i == 0)) for i in range(4)],
        )
        for q in range(4)
    ]
    panel.write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    digest = sha256(panel.read_bytes()).hexdigest()

    rows = [dict(id=q, seconds=0.01, result=dict(ids=[0, 1], complete=True)) for q in range(4)]
    (tmp_path / "base").write_text(json.dumps(dict(panel_sha256=digest, kind="local", rows=rows)))

    orders = [[1, 2, 3, 0], [1, 2, 0, 3], [1, 0, 2, 3], [0, 1, 2, 3]]
    scores = [
        dict(
            id=q,
            seconds=0.02,
            ids=list(range(4)),
            scored_pairs=7,
            scores={"score": [-order.index(i) for i in range(4)]},
        )
        for q, order in enumerate(orders)
    ]
    (tmp_path / "cascade").write_text(json.dumps(dict(panel_sha256=digest, shortlist=3, rows=scores)))

    ranked = [dict(id=q, ids=[0, 1], complete=True) for q in range(3)]
    ranked.append(dict(id=3, ids=[], complete=False, reason="timeout"))
    write_external_report(
        panel,
        ranked,
        tmp_path / "ext",
        model="test",
        revision="one",
        panel_sha256=digest,
        preprocessing="text",
        max_tokens=None,
    )

    runs = [dict(name=name, report=name) for name in ("base", "cascade", "ext")]
    (tmp_path / "runs").write_text(json.dumps(runs))
    return tmp_path


def test_table_matches_pairwise_cli_and_preserves_undefined_metrics(reports):
    before = {p: p.read_bytes() for p in reports.iterdir()}
    text = run(reports, "--json")
    assert text == run(reports, "--json")
    assert {p: p.read_bytes() for p in reports.iterdir()} == before

    table = json.loads(text)
    base, cascade, external = table["runs"]
    assert table["questions"] == 4
    assert base["metrics"]["shortlist_recall"] == {"mean": None, "queries": 0}
    assert external["latency_ms"] is None
    assert external["complete_queries"] == 3
    assert external["failures"] == [{"reason": "timeout", "count": 1}]
    assert cascade["scored_pairs"] == {"mean": 7, "queries": 4}
    assert cascade["vs_baseline"]["losses_at_least_025"] == 3

    main(
        [
            "--kind",
            "compare",
            "--cutoff",
            "2",
            "--baseline",
            str(reports / "base"),
            "--candidate",
            str(reports / "cascade"),
            str(reports / "panel"),
            "--output",
            str(reports / "pair"),
        ]
    )
    pair = json.loads((reports / "pair").read_bytes())
    assert pair["paired_ndcg"].items() <= cascade["vs_baseline"].items()
    assert pair["candidate"]["metrics"] == cascade["metrics"]
    assert pair["candidate"]["latency_ms"] == cascade["latency_ms"]
    assert cascade["metrics"]["ndcg"]["queries"] == 3
    for row in pair["rows"][:3]:
        metric = row["candidate"]
        loss = sum(metric[k] for k in ("shortlist_loss", "top_k_membership_loss", "top_k_order_loss"))
        assert loss == pytest.approx(1 - metric["ndcg"])

    assert "cascade  4" in run(reports)


@pytest.mark.parametrize("change", ["duplicate", "unknown", "fingerprint", "short", "method"])
def test_no_partial_table_on_invalid_input(reports, change):
    path = reports / "runs"
    runs = json.loads(path.read_bytes())
    if change == "duplicate":
        runs[-1]["name"] = "base"
    if change == "unknown":
        runs[-1]["methdo"] = "score"
    if change == "method":
        runs[-1]["method"] = "score"
    if change == "short":
        runs = runs[:1]
    if change == "fingerprint":
        panel = reports / "panel"
        panel.write_bytes(panel.read_bytes().replace(b"fruit", b"apple"))

    path.write_text(json.dumps(runs))
    assert "error:" in run(reports, "--json", success=False)


def test_truncated_ranking_requires_matching_snapshot_to_recover_shortlist(reports):
    path = reports / "base"
    data = json.loads(path.read_bytes())
    data.update(shortlist=3, model_id="small", device="cpu", model_sha256="a" * 64)
    path.write_text(json.dumps(data))

    runs = json.loads((reports / "runs").read_bytes())
    runs[0]["first"] = "prior"
    (reports / "runs").write_text(json.dumps(runs))

    prior = json.loads((reports / "cascade").read_bytes())
    del prior["shortlist"]
    prior.update(model_id="small", device="cpu")
    for row in prior["rows"]:
        row["scores"]["score"] = [4, 3, 2, 1]

    first = reports / "prior"
    first.write_text(json.dumps(prior))
    base = json.loads(run(reports, "--json"))["runs"][0]
    assert base["metrics"]["shortlist_recall"]["queries"] == 0
    assert base["source"]["first_stage"]["model_match"] == "name_and_device"

    prior["model_sha256"] = "a" * 64
    first.write_text(json.dumps(prior))
    base = json.loads(run(reports, "--json"))["runs"][0]
    assert base["source"]["shortlist_source"] == "first_stage_report"
    assert base["source"]["first_stage"]["report_sha256"] == sha256(first.read_bytes()).hexdigest()
    assert base["metrics"]["shortlist_recall"] == {"queries": 3, "mean": 1}

    prior["model_sha256"] = "b" * 64
    first.write_text(json.dumps(prior))
    assert "model or device" in run(reports, "--json", success=False)


def test_partial_usage_and_legacy_failure_without_reason(reports):
    path = reports / "base"
    data = json.loads(path.read_bytes())
    data["kind"] = "endpoint"
    row = data["rows"][0]
    row["result"] = {"ids": [], "complete": False}
    row["usage_summary"] = dict(known_total_tokens=78, unknown_total_attempts=2, unknown_send_calls=1)
    path.write_text(json.dumps(data))

    table = json.loads(run(reports, "--json", "--seed", "23", "--samples", "100"))
    assert (table["bootstrap_seed"], table["bootstrap_samples"], table["cutoff"]) == (23, 100, 2)
    base, cascade, external = table["runs"]
    assert base["usage"] == dict(row["usage_summary"], queries_with_usage=1, overflowed=False)
    assert base["failures"] == [{"reason": None, "count": 1}]
    assert base["metrics"]["ndcg"]["mean"] == pytest.approx(2 / 3)
    assert cascade["source"]["score_method"] == "score"
    assert external["usage"] is None
    assert external["source"]["revision"] == "one"


@pytest.mark.parametrize("option", ["--cutoff", "--samples"])
def test_rejects_invalid_bounds(reports, option):
    assert "error:" in run(reports, option, "0", success=False)
