"""Run the calibration example against the installed package."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(("gains", "expected"), [([1, 0], 1.0), ([0, 1], 0.0), ([1, None], None)])
def test_boundary_prior(tmp_path: Path, gains: list[int | None], expected: float | None) -> None:
    script = Path(__file__).resolve().parents[1] / "examples/encoder/calibrate_boundary.py"
    panel = tmp_path / "train.jsonl"
    docs = [{"id": i, "gain": gain, "score": 0} for i, gain in enumerate(gains)]
    panel.write_text(json.dumps({"id": "q", "candidates": docs}))

    result = subprocess.run(
        [sys.executable, "-I", script, panel, "--protected", "0", "--depth", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    if expected is None:
        assert result.returncode == 2
        assert "both classes" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["weight"] == expected


def test_training_guide_boundary_example(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    guide = (root / "docs/training.md").read_text(encoding="utf-8")
    sample = guide.split("cat > sample.jsonl <<'EOF'\n", 1)[1].split("\nEOF", 1)[0]
    (tmp_path / "sample.jsonl").write_text(sample + "\n", encoding="utf-8")
    section = guide.split("### Calibrate a shortlist boundary", 1)[1]
    command = section.split("```sh\n", 1)[1].split("\n```", 1)[0]
    python, script, *args = shlex.split(command.replace("\\\n", " "))
    assert python == "python"

    result = subprocess.run(
        [sys.executable, "-I", root / script, *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["informative_queries"] == 1
    assert report["weight"] == 1.0
