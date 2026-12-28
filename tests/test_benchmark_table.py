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
