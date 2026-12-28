"""Check report validation and output at the offline comparison boundaries."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from barnardia.bench.compare import main

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "benchmark_table.py"


def save(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def write_panel(folder: Path, size: int = 3) -> str:
    candidates = [dict(id=i, gain=int(i < 3)) for i in range(size)]
    path = folder / "panel"
    save(path, dict(id=0, candidates=candidates))
    return sha256(path.read_bytes()).hexdigest()


def table(folder: Path, cutoff: int = 1, encoding: str = "utf-8") -> subprocess.CompletedProcess:
    # Isolated Python ignores PYTHONIOENCODING. Configure the stream before loading the script.
    setup = (
        f"import runpy, sys; sys.stdout.reconfigure(encoding={encoding!r}, errors='replace'); "
        "runpy.run_path(sys.argv.pop(1), run_name='__main__')"
    )
    return subprocess.run(
        [sys.executable, "-I", "-c", setup, str(SCRIPT), "panel", "runs", "--cutoff", str(cutoff), "--json"],
        cwd=folder,
        capture_output=True,
        check=False,
    )


def test_incomplete_fallback_validates_prior_without_reconstructing_shortlist(tmp_path, capsys):
    digest = write_panel(tmp_path)
    model = dict(model_id="small", device="cpu", model_sha256="a" * 64, panel_sha256=digest)
    result = dict(ids=[2], complete=False)
    row = dict(id=0, result=result, seconds=0.1)
    save(tmp_path / "base", dict(rows=[row], **model))
    save(tmp_path / "case", dict(rows=[row], shortlist=2, **model))
    save(tmp_path / "runs", [dict(name="a", report="base"), dict(name="b", report="case", first="prior")])

    prior = dict(id=0, ids=[0, 1, 2], scores={"score": [3, 2, 1]}, seconds=0.1)
    save(tmp_path / "prior", dict(rows=[prior], **model))
    process = table(tmp_path)
    assert process.returncode == 0, process.stderr
    candidate = json.loads(process.stdout)["runs"][1]
    assert candidate["failures"] == [{"reason": None, "count": 1}]
    assert candidate["metrics"]["shortlist_recall"]["queries"] == 0

    for change, message in [
        (dict(ids=[0, 1, 8]), "candidate IDs"),
        (dict(scores={"score": [3, 2, float("nan")]}), "finite score"),
        (dict(scores={"score": ["bad", 2, 1]}), "finite score"),
    ]:
        save(tmp_path / "prior", dict(rows=[prior | change], **model))
        process = table(tmp_path)
        assert (process.returncode, process.stdout) == (2, b"")
        assert message in process.stderr.decode()

        args = ["--kind", "compare", "--cutoff", "1", str(tmp_path / "panel")]
        for flag, name in [("--baseline", "base"), ("--candidate", "case"), ("--candidate-first", "prior")]:
            args.extend([flag, str(tmp_path / name)])
        with pytest.raises(SystemExit, match="2"):
            main(args)
        output = capsys.readouterr()
        assert not output.out
        assert message in output.err
