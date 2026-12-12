"""Review publication of fixtures and deleted files without touching real data."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import check_public_history


def test_public_fixture_is_allowed_and_unreviewed_json_is_rejected():
    for name in ("deal-request.json", "local-deal-request.json", "local-score-request.json"):
        assert check_public_history.path_issue(f"examples/{name}") is None
    assert check_public_history.path_issue("metrics.json") is not None
    assert check_public_history.path_issue("checkpoint.SAFETENSORS") is not None


def test_approved_png_bytes_are_limited_to_the_reviewed_path() -> None:
    data = Path("assets/logo.png").read_bytes()

    assert check_public_history.approved_png({"assets/logo.png"}, data)
    assert not check_public_history.approved_png({"assets/logo.png"}, data + b"changed")
    assert not check_public_history.approved_png({"assets/logo.png", "other.png"}, data)


def test_deleted_file_is_still_reported():
    with TemporaryDirectory() as directory:

        def git(*args):
            return subprocess.check_output(
                [
                    "git",
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.test",
                    "-c",
                    "commit.gpgsign=false",
                    *args,
                ],
                cwd=directory,
            )

        git("init", "--quiet")
        file = Path(directory) / "metrics.json"
        file.write_text("{}\n")
        git("add", "metrics.json")
        git("commit", "--quiet", "-m", "Add a fixture")
        git("rm", "--quiet", "metrics.json")
        git("commit", "--quiet", "-m", "Remove the fixture")
        with patch.object(check_public_history, "git", git):
            count, blobs, issues = check_public_history.scan("HEAD")

    assert (count, blobs) == (2, 1)
    assert [(path, issue) for _, path, issue in issues] == [
        ("metrics.json", "JSON outside the public fixture allowlist")
    ]


def test_opt_in_identity_check_reports_roles_without_addresses():
    with TemporaryDirectory() as directory:

        def git(*args):
            return subprocess.check_output(
                [
                    "git",
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.test",
                    "-c",
                    "commit.gpgsign=false",
                    *args,
                ],
                cwd=directory,
            )

        git("init", "--quiet")
        git(
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "Add fixture commit",
            "--author=Fixture <fixture@users.noreply.github.com>",
        )
        with patch.object(check_public_history, "git", git):
            assert check_public_history.scan("HEAD") == (1, 0, [])
            count, blobs, issues = check_public_history.scan("HEAD", require_noreply=True)
        assert (count, blobs) == (1, 0)
        assert [(path, issue) for _, path, issue in issues] == [
            ("(commit identity)", "committer email is not GitHub noreply")
        ]
