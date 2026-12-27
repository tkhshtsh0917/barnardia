"""Regression tests for publishing comparisons and reusing legacy options."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from barnardia.bench.compare import main, render


def inputs(
    directory: Path, identifier: str = "doc", gain: object = 1, *, alternative: str | None = None
) -> list[str]:
    panel = directory / "panel.jsonl"
    doc = {"id": identifier, "text": "text", "gain": gain}
    docs = [doc]
    if alternative is not None:
        docs.append({"id": alternative, "text": "alternative", "gain": None})

    panel.write_text(json.dumps({"id": "q", "query": "query", "candidates": docs}) + "\n")
    report = directory / "report.json"
    row = {"id": "q", "seconds": 1, "result": {"ids": [item["id"] for item in docs], "complete": True}}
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


@pytest.mark.parametrize("gain", [True, False, 1.0, 0.0, 2, "1"])
def test_invalid_gain_never_reaches_output(tmp_path: Path, gain: object, capsys) -> None:
    output = tmp_path / "result"
    with pytest.raises(SystemExit, match="2"):
        main([*inputs(tmp_path, gain=gain), "--diagnostics", "--output", str(output)])

    assert "integer 0 or 1" in capsys.readouterr().err
    assert not output.exists()


def test_legacy_namespace_matches_default_cli(tmp_path: Path, capsys) -> None:
    argv = inputs(tmp_path)
    options = argparse.Namespace(
        baseline=tmp_path / "report.json",
        candidate=tmp_path / "report.json",
        panel=tmp_path / "panel.jsonl",
        baseline_method=None,
        candidate_method=None,
        baseline_first=None,
        candidate_first=None,
        cutoff=10,
        samples=3000,
        seed=42,
    )
    main(argv)

    assert render(options) + "\n" == capsys.readouterr().out


def test_symlink_parent_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    child = tmp_path / "real" / "sub"
    child.mkdir(parents=True)
    Path("shortcut").symlink_to(child, target_is_directory=True)

    main([*inputs(tmp_path), "--output", "shortcut/../result.json"])

    output = child.parent / "result.json"
    assert json.loads(output.read_bytes())["cutoff"] == 10
    assert set(child.parent.iterdir()) == {child, output}


def test_stdout_rejects_surrogate_escapes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="surrogateescape")
    with monkeypatch.context() as patch:
        patch.setattr("sys.stdout", stream)
        with pytest.raises(SystemExit, match="2"):
            main([*inputs(tmp_path, "\udc80"), "--diagnostics"])
    stream.flush()
    assert stream.buffer.getvalue() == b""


def test_cleanup_failure_warns_after_publication(tmp_path: Path, monkeypatch, capsys) -> None:
    args = [*inputs(tmp_path, "文書"), "--diagnostics"]
    output = tmp_path / "result.json"
    main(args)
    expected = capsys.readouterr().out.encode("utf-8")

    unlink = os.unlink

    def fail_cleanup(path, **kwargs):
        if Path(path).name == "comparison.json":
            raise PermissionError("cleanup denied")
        return unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", fail_cleanup)
        main([*args, "--output", str(output)])

        captured = capsys.readouterr()
        assert captured.out == ""
        assert "warning" in captured.err
        assert "cleanup denied" in captured.err
        assert output.read_bytes() == expected

        with pytest.raises(SystemExit, match="2"):
            main([*args, "--output", str(output)])

    assert output.name in capsys.readouterr().err
    assert output.read_bytes() == expected


@pytest.mark.parametrize("mode", ["broken", "absent", "closed", "closed_fd"])
@pytest.mark.parametrize("existing", [False, True])
def test_publication_status_with_unavailable_stderr(tmp_path: Path, mode: str, existing: bool) -> None:
    output = tmp_path / "result.json"
    args = [*inputs(tmp_path), "--output", str(output)]
    if existing:
        output.write_bytes(b"original")

    script = """
import os
import sys
from barnardia.bench.compare import main

def fail_cleanup(path, **kwargs):
    raise PermissionError("cleanup denied")

os.unlink = fail_cleanup
if sys.argv[1] == "absent":
    sys.stderr = None
elif sys.argv[1] == "closed":
    sys.stderr.close()
elif sys.argv[1] == "closed_fd":
    os.close(2)
else:
    reader, writer = os.pipe()
    os.close(reader)
    os.dup2(writer, 2)
    os.close(writer)
main(sys.argv[2:])
"""
    result = subprocess.run([sys.executable, "-c", script, mode, *args], capture_output=True)

    assert result.stdout == b""
    if existing:
        assert result.returncode == 2
        assert output.read_bytes() == b"original"
    else:
        assert result.returncode == 0
        assert json.loads(output.read_bytes())["cutoff"] == 10


def test_cleanup_permission_error_preserves_published_mode(tmp_path: Path, monkeypatch, capsys) -> None:
    args = inputs(tmp_path)
    output = tmp_path / "result.json"
    unlink = os.unlink

    def deny_once(path, **kwargs):
        if Path(path).name == "comparison.json":
            output.chmod(0o640)
            monkeypatch.setattr(os, "unlink", unlink)
            raise PermissionError("cleanup denied")
        return unlink(path, **kwargs)

    monkeypatch.setattr(os, "unlink", deny_once)
    main([*args, "--output", str(output)])

    assert output.stat().st_mode & 0o777 == 0o640
    assert "cleanup denied" in capsys.readouterr().err
    assert json.loads(output.read_bytes())["cutoff"] == 10


def test_existing_output_error_respects_stderr_encoding(tmp_path: Path) -> None:
    output = tmp_path / "結果"
    output.write_bytes(b"original")
    args = [*inputs(tmp_path), "--output", str(output)]

    result = subprocess.run(
        [sys.executable, "-m", "barnardia", "bench", *args],
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
        capture_output=True,
    )

    assert result.returncode == 2
    assert result.stdout == b""
    assert r"\u7d50\u679c" in result.stderr.decode("ascii")
    assert output.read_bytes() == b"original"


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
def test_cleanup_warning_and_error_share_one_bom(tmp_path: Path, encoding: str) -> None:
    output = tmp_path / "結果"
    output.write_bytes(b"original")
    args = [*inputs(tmp_path), "--output", str(output)]
    script = """
import sys
from pathlib import Path
from barnardia.bench.compare import main

def fail_cleanup(self):
    raise PermissionError("cleanup denied")

Path.rmdir = fail_cleanup
main(sys.argv[1:])
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        env={**os.environ, "PYTHONIOENCODING": encoding},
        capture_output=True,
    )

    assert result.returncode == 2
    assert result.stdout == b""
    assert result.stderr.startswith("".encode(encoding))
    message = result.stderr.decode(encoding)
    assert "\ufeff" not in message
    assert "cleanup denied" in message
    assert "error:" in message
    assert output.name in message
    assert output.read_bytes() == b"original"


def test_legacy_namespace_can_add_judgments(tmp_path: Path, capsys) -> None:
    argv = inputs(tmp_path, gain=None)
    report = tmp_path / "report.json"
    panel = tmp_path / "panel.jsonl"
    path = tmp_path / "votes.json"
    path.write_text(
        json.dumps(
            {
                "panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(),
                "criterion": "gain",
                "judgments": [{"query_id": "q", "document_id": "doc", "gain": 1}],
            }
        )
    )
    options = argparse.Namespace(
        baseline=report,
        candidate=report,
        panel=panel,
        baseline_method=None,
        candidate_method=None,
        baseline_first=None,
        candidate_first=None,
        cutoff=10,
        samples=3000,
        seed=42,
        judgments=path,
    )

    with pytest.raises(ValueError, match="requires --headroom"):
        render(options)

    options.headroom = True
    main([*argv, "--headroom", "--judgments", str(path)])
    assert render(options) + "\n" == capsys.readouterr().out


@pytest.mark.parametrize("errors", ["replace", "ignore", "backslashreplace", "strict"])
def test_ascii_stdout_preserves_judgment_ids(tmp_path: Path, errors: str) -> None:
    identifier = 'あ🌱"\\u1234'
    args = inputs(tmp_path, identifier, gain=None, alternative="?")
    digest = hashlib.sha256((tmp_path / "panel.jsonl").read_bytes()).hexdigest()
    judgments = tmp_path / "votes.json"
    judgments.write_text(json.dumps({"panel_sha256": digest, "criterion": "gain", "judgments": []}))

    result = subprocess.run(
        [sys.executable, "-m", "barnardia", "bench", *args, "--headroom", "--judgments", str(judgments)],
        env={**os.environ, "PYTHONIOENCODING": f"ascii:{errors}"},
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    row = json.loads(result.stdout.decode("ascii"))["rows"][0]
    assert row["headroom"]["baseline"]["next_judgment_id"] == identifier
    assert row["headroom"]["candidate"]["next_judgment_id"] == identifier


@pytest.mark.parametrize("errors", ["replace", "ignore"])
def test_stdout_rejects_loss_of_ascii_characters(tmp_path: Path, errors: str) -> None:
    # CP864 has an Arabic percent sign in place of the ASCII percent sign.
    args = inputs(tmp_path, "%", gain=None, alternative="?")
    result = subprocess.run(
        [sys.executable, "-m", "barnardia", "bench", *args, "--diagnostics"],
        env={**os.environ, "PYTHONIOENCODING": f"cp864:{errors}"},
        capture_output=True,
    )

    assert result.returncode == 2
    assert result.stdout == b""
    assert "--output" in result.stderr.decode("cp864")


def test_stdout_encodes_the_report_and_newline_together(tmp_path: Path) -> None:
    args = inputs(tmp_path, "文書")
    result = subprocess.run(
        [sys.executable, "-m", "barnardia", "bench", *args, "--diagnostics"],
        env={**os.environ, "PYTHONIOENCODING": "punycode:strict"},
        capture_output=True,
    )

    assert result.returncode == 0
    row = json.loads(result.stdout.decode("punycode"))["rows"][0]
    assert row["diagnostics"]["candidate_first"]["id"] == "文書"


def test_stdout_rejects_codecs_that_buffer_the_entire_report(tmp_path: Path) -> None:
    args = inputs(tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "barnardia", "bench", *args, "--review-only"],
        env={**os.environ, "PYTHONIOENCODING": "idna:strict"},
        capture_output=True,
    )

    assert result.returncode == 2
    assert result.stdout == b""


def test_missing_stdout_requires_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = inputs(tmp_path)
    output = tmp_path / "result.json"
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", None)
        with pytest.raises(SystemExit, match="2"):
            main(args)
        main([*args, "--output", str(output)])

    assert json.loads(output.read_bytes())["cutoff"] == 10
