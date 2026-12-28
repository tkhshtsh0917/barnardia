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
        (dict(scores={"score": None}), "finite score"),
        (dict(scores={"score": [10**400, 2, 1]}), "finite score"),
        (dict(scores={"score": [3, 2, float("nan")]}), "finite score"),
        (dict(scores={"score": ["bad", 2, 1]}), "finite score"),
    ]:
        save(tmp_path / "prior", dict(rows=[prior | change], **model))
        process = table(tmp_path)
        assert (process.returncode, process.stdout) == (2, b"")
        assert message in process.stderr.decode()
        assert "prior question 0" in process.stderr.decode()

        args = ["--kind", "compare", "--cutoff", "1", str(tmp_path / "panel")]
        for flag, name in [("--baseline", "base"), ("--candidate", "case"), ("--candidate-first", "prior")]:
            args.extend([flag, str(tmp_path / name)])
        with pytest.raises(SystemExit, match="2"):
            main(args)
        output = capsys.readouterr()
        assert not output.out
        assert message in output.err
        assert "prior question 0" in output.err

    save(tmp_path / "prior", dict(rows=[prior | {"scores": None}], **model))
    process = table(tmp_path)
    assert (process.returncode, process.stdout) == (2, b"")
    assert b"prior: first-stage report" in process.stderr


def test_large_loss_includes_exact_quarter_despite_rounding(tmp_path):
    digest = write_panel(tmp_path, size=257)
    runs = []
    for name, ranks in [
        ("base", [3, 8, 256]),
        ("below", [79, 255, 256]),
        ("equal", [80, 255, 256]),
        ("above", [81, 255, 256]),
    ]:
        others = iter(i for i in range(1, 258) if i not in ranks)
        scores = [-rank for rank in [*ranks, *others]]
        row = dict(id=0, ids=list(range(257)), scores={"score": scores}, seconds=0.1)
        save(tmp_path / name, dict(panel_sha256=digest, rows=[row]))
        runs.append(dict(name=name, report=name))

    save(tmp_path / "runs", runs)
    process = table(tmp_path, cutoff=255)
    assert process.returncode == 0, process.stderr
    changes = [run["vs_baseline"] for run in json.loads(process.stdout)["runs"][1:]]
    assert changes[1]["mean_delta"] == pytest.approx(-0.25)
    assert [change["losses_at_least_025"] for change in changes] == [0, 1, 1]


def test_json_never_silently_replaces_model_or_failure_text(tmp_path):
    digest = write_panel(tmp_path)
    result = dict(ids=[1], complete=False, reason="quota 100%")
    row = dict(id=0, result=result, seconds=0.1)
    save(tmp_path / "report", dict(panel_sha256=digest, rows=[row], model="日本語 50%"))
    save(tmp_path / "runs", [dict(name=name, report="report") for name in ("a", "b")])

    for encoding in ("utf-8", "ascii"):
        process = table(tmp_path, encoding=encoding)
        assert process.returncode == 0, process.stderr
        candidate = json.loads(process.stdout.decode(encoding))["runs"][1]
        assert candidate["source"]["model"] == "日本語 50%"
        assert candidate["failures"] == [dict(reason="quota 100%", count=1)]

    process = table(tmp_path, encoding="cp864")
    assert (process.returncode, process.stdout) == (2, b"")
    assert b"cannot preserve" in process.stderr
    assert b"--output" not in process.stderr


def test_model_identifiers_and_shared_embedding_latency(tmp_path):
    digest = write_panel(tmp_path)
    scores = {"dot": [1, 2, 3], "cosine": [2, 1, 3]}
    row = dict(id=0, ids=[0, 1, 2], scores=scores, seconds=0.125)
    embedding = dict(kind="embedding", model_id="embed", rows=[row], panel_sha256=digest)
    save(tmp_path / "embedding", embedding)

    result = dict(ids=[2, 1], complete=True)
    local = dict(kind="local", cross_encoder="first", final_model="last", shortlist=2)
    local.update(rows=[dict(id=0, result=result, seconds=0.25)], panel_sha256=digest)
    save(tmp_path / "local", local)

    cascade = dict(embedding, kind="cross", model_id="small", final_model_id="large", shortlist=2)
    save(tmp_path / "cascade", cascade)
    runs = [dict(name=key, method=key, report="embedding") for key in scores]
    runs.extend([dict(name="local", report="local"), dict(name="cross", report="cascade", method="dot")])
    save(tmp_path / "runs", runs)

    process = table(tmp_path)
    assert process.returncode == 0, process.stderr
    dot, cosine, scheduled, cross = json.loads(process.stdout)["runs"]
    assert dot["latency_ms"] == cosine["latency_ms"]
    assert dot["latency_ms"]["p95"] == 125
    assert dot["source"]["model_id"] == dot["source"]["model"] == "embed"
    assert cosine["source"]["score_method"] == "cosine"
    assert scheduled["source"]["cross_encoder"] == scheduled["source"]["model"] == "first"
    assert scheduled["source"]["final_model"] == "last"
    assert cross["source"]["model_id"] == "small"
    assert cross["source"]["final_model_id"] == "large"


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_rejects_unpaired_surrogate_in_local_model_name(tmp_path, encoding):
    digest = write_panel(tmp_path)
    row = dict(id=0, ids=[0, 1, 2], scores={"score": [3, 2, 1]}, seconds=0.1)
    report = dict(kind="cross", panel_sha256=digest, rows=[row], model_id="local-\udc80")
    save(tmp_path / "report", report)
    save(tmp_path / "runs", [dict(name=name, report="report") for name in ("a", "b")])

    process = table(tmp_path, encoding=encoding)
    assert (process.returncode, process.stdout) == (2, b"")
    assert b"surrogate" in process.stderr


@pytest.mark.parametrize(
    "change",
    [
        {"rows": [None]},
        {"rows": [{}]},
        {"model_sha256": "broken"},
        {"model_id": "different"},
    ],
)
def test_prior_metadata_errors_identify_the_file(tmp_path, change):
    digest = write_panel(tmp_path)
    model = dict(model_id="small", device="cpu", panel_sha256=digest)
    row = dict(id=0, result=dict(ids=[2], complete=False), seconds=0.1)
    save(tmp_path / "case", dict(rows=[row], shortlist=2, **model))
    save(tmp_path / "runs", [dict(name="a", report="case"), dict(name="b", report="case", first="prior")])

    prior = dict(id=0, ids=[0, 1, 2], scores={"score": [3, 2, 1]}, seconds=0.1)
    save(tmp_path / "prior", dict(rows=[prior], **model) | change)

    process = table(tmp_path)
    assert (process.returncode, process.stdout) == (2, b"")
    assert b"prior:" in process.stderr
