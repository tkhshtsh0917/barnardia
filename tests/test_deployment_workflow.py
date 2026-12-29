"""Exercise a complete upgrade from a judged external panel to a served ranking."""

import json
import runpy
from hashlib import sha256
from pathlib import Path

from test_cross_cli_workflow import cli, snapshot_at, write_panel
from test_serving import http_rerank, network_server
from transformers import AutoTokenizer

from barnardia.bench.external import write_external_report

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "encoder" / "judgments.py"


def train_export(root: Path, validation: Path) -> Path:
    """Import two runs, review them, and train on only the resulting training split."""
    windows = runpy.run_path(str(EXAMPLE))["example"](root)
    assert [w["split"] for w in windows] == ["train"]
    assert windows[0]["id"] != json.loads(validation.read_bytes())["id"]

    training = root / "training.jsonl"
    training.write_bytes(json.dumps(windows[0]).encode())
    base, run, export = (root / name for name in ("base", "run", "export"))
    snapshot_at(base, "bert", extra_tokens=("apple", "lemon", "pear", "which", "fruit", "is", "citrus", "?"))

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    pairs = {
        tuple(tokenizer(windows[0]["query"], doc["text"])["input_ids"]) for doc in windows[0]["candidates"]
    }
    assert len(pairs) == 3
    assert all(tokenizer.unk_token_id not in pair for pair in pairs)

    cli(
        "train",
        "cross",
        "--model",
        base,
        "--train-panel",
        training,
        "--validation-panel",
        validation,
        "--objectives",
        "listwise",
        "--epochs",
        "1",
        "--seeds",
        "42",
        "--output",
        run,
    )
    cli("train", "export-cross", "--training", run, "--output", export)
    return export


def test_external_review_to_served_comparison(tmp_path: Path) -> None:
    panel = tmp_path / "validation.jsonl"
    request = write_panel(panel, "validation query")
    model = train_export(tmp_path, panel)
    options = ["--cross-encoder", str(model)]
    local = json.loads(cli("rerank", *options, request=request))

    with network_server("http", options) as port:
        served = http_rerank(port, request)

    reports = tmp_path / "scores"
    cli("bench", "--kind", "local", *options, "--output", reports, panel)
    measured = json.loads((reports / "validation.json").read_bytes())["rows"]
    assert len(measured) == 1
    assert measured[0]["id"] == "validation"
    assert sorted(local["ids"]) == ["a", "b", "c"]
    for ranking in (local, served, measured[0]["result"]):
        assert ranking["complete"] is True
        assert ranking["reason"] is None
        assert ranking["ids"] == local["ids"]

    external = tmp_path / "served.json"
    write_external_report(
        panel,
        [dict(id="validation", ids=served["ids"], complete=served["complete"])],
        external,
        panel_sha256=sha256(panel.read_bytes()).hexdigest(),
        model="served",
        revision="1",
        preprocessing="plain text",
        max_tokens=None,
    )
    imported = json.loads(external.read_bytes())["rows"][0]["result"]
    assert imported == {"ids": local["ids"], "complete": True}

    result = json.loads(
        cli(
            "bench",
            "--kind",
            "compare",
            "--baseline",
            reports / "validation.json",
            "--candidate",
            external,
            "--cutoff",
            "3",
            panel,
        )
    )
    assert result["paired_ndcg"]["ties"] == 1
    assert result["candidate"]["latency_ms"] is None
