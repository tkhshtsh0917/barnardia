"""Check the training window example from an installed wheel."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def sample(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples" / "encoder"
    source = tmp_path / "sample.jsonl"
    source.write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "How do I reset my password?",
                "anchor": "a",
                "candidates": [
                    {"id": "a", "text": "Use the reset link.", "score": 1, "gain": 1},
                    {"id": "b", "text": "Reset your device.", "score": 2, "gain": 0},
                    {
                        "id": "c",
                        "text": "Use account recovery to replace your password.",
                        "score": 3,
                        "gain": 1,
                    },
                    {"id": "d", "text": "Profile settings.", "score": 4, "gain": None},
                    {"id": "e", "text": "See the homepage.", "score": 0, "gain": 0},
                ],
            }
        )
        + "\n"
    )
    return example / "windows.py", source


def test_uniform_and_hard_windows(tmp_path, sample):
    script, source = sample
    output = tmp_path / "panels"
    subprocess.run(
        [sys.executable, "-I", script, source, output, "--width", "3", "--seed", "0"],
        check=True,
    )
    for name in ("uniform", "hard"):
        row = json.loads((output / f"{name}.jsonl").read_bytes())
        gains = {doc["id"]: doc["gain"] for doc in row["candidates"]}
        assert len(gains) == 3
        assert gains["a"] == 1
        assert "d" not in gains
        if name == "hard":
            assert gains == {"a": 1, "b": 0, "c": 1}
        else:
            assert gains == {"a": 1, "b": 0, "e": 0}

    other = tmp_path / "other"
    subprocess.run(
        [sys.executable, "-I", script, source, other, "--width", "3", "--seed", "0", "--prior", "10"],
        check=True,
    )
    assert (other / "uniform.jsonl").read_bytes() == (output / "uniform.jsonl").read_bytes()


@pytest.mark.parametrize(("gain", "prior"), [(1.0, "0"), (True, "0"), (1, "-1"), (1, "nan")])
def test_reject_invalid_window_inputs(tmp_path, sample, gain, prior):
    script, source = sample
    row = json.loads(source.read_bytes())
    row["candidates"][0]["gain"] = gain
    source.write_text(json.dumps(row))
    output = tmp_path / "invalid"

    result = subprocess.run(
        [sys.executable, "-I", script, source, output, "--width", "3", "--prior", prior],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "ValueError" in result.stderr
    assert not output.exists()
