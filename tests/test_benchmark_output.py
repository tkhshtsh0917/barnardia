"""Regression tests for publishing comparisons and reusing legacy options."""

import hashlib
import json
from pathlib import Path

import pytest

from barnardia.bench.compare import main


def inputs(directory: Path, identifier: str = "doc", gain: object = 1) -> list[str]:
    panel = directory / "panel.jsonl"
    doc = {"id": identifier, "text": "text", "gain": gain}
    panel.write_text(json.dumps({"id": "q", "query": "query", "candidates": [doc]}) + "\n")
    report = directory / "report.json"
    row = {"id": "q", "seconds": 1, "result": {"ids": [identifier], "complete": True}}
    digest = hashlib.sha256(panel.read_bytes()).hexdigest()
    report.write_text(json.dumps({"kind": "local", "panel_sha256": digest, "rows": [row]}))

    return ["--kind", "compare", "--baseline", str(report), "--candidate", str(report), str(panel)]


def test_invalid_unicode_leaves_output_available_for_retry(tmp_path: Path) -> None:
    output = tmp_path / "comparison.json"
    flags = ["--diagnostics", "--output", str(output)]
    with pytest.raises(SystemExit) as error:
        main(inputs(tmp_path, "\ud800") + flags)
    assert error.value.code == 2
    assert not output.exists()

    main(inputs(tmp_path, "文書") + flags)
    result = json.loads(output.read_bytes())
    assert result["rows"][0]["diagnostics"]["candidate_first"]["id"] == "文書"


def test_write_failure_discards_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = inputs(tmp_path)
    output = tmp_path / "result"
    original = set(tmp_path.iterdir())

    def fail(path: Path, data: bytes) -> None:
        with path.open("wb") as handle:
            handle.write(data[:3])
        assert not output.exists()
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", fail)
        with pytest.raises(SystemExit, match="2"):
            main([*args, "--output", str(output)])

    assert set(tmp_path.iterdir()) == original
    main([*args, "--output", str(output)])
    assert json.loads(output.read_bytes())["cutoff"] == 10


def test_existing_output_is_preserved(tmp_path: Path) -> None:
    output = tmp_path / "result"
    output.write_bytes(b"original")
    args = inputs(tmp_path)
    original = set(tmp_path.iterdir())

    with pytest.raises(SystemExit, match="2"):
        main([*args, "--output", str(output)])

    assert output.read_bytes() == b"original"
    assert set(tmp_path.iterdir()) == original
