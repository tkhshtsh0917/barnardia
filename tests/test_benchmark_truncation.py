"""Check measured first-pair lengths and comparisons with earlier reports."""

import json
from pathlib import Path

import pytest
from test_benchmark_compare import comparison as comparison
from test_benchmark_compare import run
from test_cross_cli_workflow import snapshot_at, write_panel
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from barnardia.bench.truncation import FirstInput
from barnardia.cli import main


def test_record_final_tokenizer_counts(tmp_path: Path, capsys) -> None:
    first, final = tmp_path / "first", tmp_path / "final"
    snapshot_at(first, "bert")
    snapshot_at(final, "bert")
    config = final / "config.json"
    settings = json.loads(config.read_text())
    config.write_text(json.dumps({**settings, "barnardia_max_length": 8}))
    panel = tmp_path / "panel.jsonl"
    write_panel(panel, "query " * 20)

    args = [
        "bench",
        "--kind",
        "cross",
        "--model",
        str(first),
        "--final-model",
        str(final),
        "--shortlist",
        "2",
        "--output",
    ]
    main([*args, str(tmp_path / "new"), "--record-truncation", str(panel)])
    main([*args, str(tmp_path / "old"), str(panel)])
    capsys.readouterr()

    def report(name: str) -> dict:
        return json.loads((tmp_path / name / "panel.json").read_text())

    before, after = report("old"), report("new")
    row = after["rows"][0]
    assert "first_input" not in before["rows"][0]
    assert row["scores"] == before["rows"][0]["scores"]
    assert row["first_input"]["query"][0] == 20
    assert row["first_input"]["query"][1] < 8
    assert row["first_input"]["id"] == row["ids"][row["scores"]["score"].index(3)]

    run(tmp_path, panel, before, after, "--truncation", "--headroom", "--diagnostics")
    report_data = json.loads(capsys.readouterr().out)
    assert report_data["truncation"] == [
        {"baseline": "unknown", "candidate": "query", "queries": 1, "first_changed": 0}
    ]


@pytest.mark.parametrize(
    ("q", "d", "status"),
    [
        ([8, 8], [5, 5], "neither"),
        ([9, 8], [5, 5], "query"),
        ([8, 8], [5, 4], "document"),
        ([9, 8], [5, 4], "both"),
    ],
)
def test_recorded_lengths(comparison, tmp_path: Path, capsys, q: list, d: list, status: str) -> None:
    panel, baseline, candidate = comparison
    candidate["rows"][0]["first_input"] = {"id": "1", "query": q, "document": d}

    run(tmp_path, panel, baseline, candidate, "--truncation")
    result = json.loads(capsys.readouterr().out)
    assert result["rows"][0]["truncation"] == {
        "baseline": "unknown",
        "candidate": status,
        "first_changed": True,
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"id": 1},
        {"query": [1, 2]},
        {"document": [True, 1]},
        {"document": [5]},
        {"query": [1, -1]},
    ],
)
def test_reject_inconsistent_record(comparison, tmp_path: Path, bad: dict) -> None:
    panel, baseline, candidate = comparison
    candidate["rows"][0]["first_input"] = {"id": "1", "query": [2, 2], "document": [4, 3], **bad}

    with pytest.raises(SystemExit, match="2"):
        run(tmp_path, panel, baseline, candidate, "--truncation")


def test_reject_stochastic_retokenization() -> None:
    model = BPE({"a": 0, "b": 1, "ab": 2}, [("a", "b")], dropout=0.5)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(model))

    with pytest.raises(ValueError, match="BPE dropout"):
        FirstInput().bind(tokenizer, 128)

    tokenizer.backend_tokenizer.model.dropout = 0.0
    FirstInput().bind(tokenizer, 128)
