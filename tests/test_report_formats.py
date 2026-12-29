"""Exercise older scored and ranked runs through the CLI and reader recipe."""

import json
import runpy
from hashlib import sha256
from pathlib import Path

import pytest

from barnardia.bench.compare import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RECIPE = runpy.run_path(str(EXAMPLES / "evidence_compare.py"))
RANKED = {"result": {"ids": ["b", "a"], "complete": True}}
SCORED = {"ids": ["a", "b"], "scores": {"X": [0.95, 0.1]}}


def inputs(root: Path, rows: list[dict]) -> tuple[Path, Path, Path]:
    docs = [dict(id="a", text="apple", gain=0), dict(id="b", text="lemon", gain=1)]
    questions = [dict(id=i, query="Which fruit is citrus?", candidates=docs) for i in range(len(rows))]
    panel = root / "questions.jsonl"
    panel.write_bytes("".join(json.dumps(q) + "\n" for q in questions).encode())
    digest = sha256(panel.read_bytes()).hexdigest()

    report = root / "run.json"
    records = [dict(row, id=i, seconds=1) for i, row in enumerate(rows)]
    report.write_bytes(json.dumps(dict(panel_sha256=digest, rows=records)).encode())
    spec = json.loads((EXAMPLES / "evidence.json").read_bytes())
    run = spec["runs"][0]
    original = run["rows"][0]
    run.update(report=report.name, report_sha256=sha256(report.read_bytes()).hexdigest(), rows=[])
    labels = [dict(spec["labels"][0], id=q["id"]) for q in questions]
    spec.update(panel_sha256=digest, labels=labels, runs=[run])

    for label in labels:
        row = dict(original, id=label["id"])
        row["record_sha256"] = RECIPE["fingerprint"](spec, run, label, row)
        run["rows"].append(row)

    manifest = root / "reader.json"
    manifest.write_bytes(json.dumps(spec).encode())
    return panel, report, manifest


def compare(panel: Path, report: Path) -> None:
    main(
        [
            "--kind",
            "compare",
            "--baseline",
            str(report),
            "--candidate",
            str(report),
            "--cutoff",
            "2",
            str(panel),
        ]
    )


@pytest.mark.parametrize(
    "rows", [[RANKED, SCORED], [SCORED, RANKED], [{**RANKED, **SCORED}], [RANKED, {**RANKED, **SCORED}]]
)
def test_ambiguous_reports_fail_in_both_readers(
    tmp_path: Path, rows: list[dict], capsys: pytest.CaptureFixture[str]
) -> None:
    panel, report, manifest = inputs(tmp_path, rows)

    with pytest.raises(ValueError, match="ranking format"):
        RECIPE["compare"](panel, manifest)
    with pytest.raises(SystemExit) as exc:
        compare(panel, report)
    assert exc.value.code == 2
    assert "ranking format" in capsys.readouterr().err


@pytest.mark.parametrize(("row", "method", "ndcg"), [(RANKED, None, 1.0), (SCORED, "X", 0.63092975357)])
def test_uniform_legacy_reports_keep_their_method(
    tmp_path: Path, row: dict, method: str | None, ndcg: float, capsys: pytest.CaptureFixture[str]
) -> None:
    panel, report, manifest = inputs(tmp_path, [row, row])
    compare(panel, report)
    baseline = json.loads(capsys.readouterr().out)["baseline"]

    assert baseline["metadata"]["score_method"] == method
    assert baseline["metrics"]["ndcg"]["mean"] == pytest.approx(ndcg)
    assert RECIPE["compare"](panel, manifest)["runs"][0]["ndcg"] == pytest.approx(ndcg)


@pytest.mark.parametrize("reverse", [False, True])
def test_inferred_score_name_cannot_change_between_rows(
    tmp_path: Path, reverse: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    unnamed = dict(SCORED, scores={"": [0.1, 0.9]})
    rows = [SCORED, unnamed] if reverse else [unnamed, SCORED]
    panel, report, manifest = inputs(tmp_path, rows)

    with pytest.raises(ValueError, match="choose a score field"):
        RECIPE["compare"](panel, manifest)
    with pytest.raises(SystemExit) as exc:
        compare(panel, report)
    assert exc.value.code == 2
    assert "choose a score field" in capsys.readouterr().err


def test_consistent_empty_legacy_name_is_preserved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unnamed = dict(SCORED, scores={"": [0.1, 0.9]})
    multiple = dict(SCORED, scores={"X": [0.95, 0.1], "": [0.1, 0.9]})
    panel, report, manifest = inputs(tmp_path, [unnamed, multiple])
    compare(panel, report)
    baseline = json.loads(capsys.readouterr().out)["baseline"]

    assert baseline["metadata"]["score_method"] == ""
    assert baseline["metrics"]["ndcg"]["mean"] == 1
    assert RECIPE["compare"](panel, manifest)["runs"][0]["ndcg"] == 1


def test_explicit_empty_score_name_selects_the_same_column_in_both_recipes(tmp_path: Path) -> None:
    row = dict(SCORED, scores={"X": [0.95, 0.1], "": [0.1, 0.9]})
    panel, report, manifest = inputs(tmp_path, [row])
    spec = json.loads(manifest.read_bytes())
    run = spec["runs"][0]
    run["method"] = ""
    record = run["rows"][0]
    record["record_sha256"] = RECIPE["fingerprint"](spec, run, spec["labels"][0], record)
    manifest.write_bytes(json.dumps(spec).encode())
    assert RECIPE["compare"](panel, manifest)["runs"][0]["ndcg"] == 1

    runs = [
        dict(name=name, report=report.name, method=key) for name, key in [("unnamed", ""), ("named", "X")]
    ]
    table_path = tmp_path / "runs.json"
    table_path.write_bytes(json.dumps(runs).encode())
    build = runpy.run_path(str(EXAMPLES / "benchmark_table.py"))["build_table"]
    table = build(panel, table_path, 2, 10, 0)
    assert table["runs"][0]["metrics"]["ndcg"]["mean"] == 1
    assert table["runs"][1]["metrics"]["ndcg"]["mean"] < 1
