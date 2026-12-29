"""Read saved outputs without using the current writers to generate expectations."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from test_cli import cli_result, run_cli
from upgrade_samples import ANSWERS, EXTERNAL, LEGACY, ORIGINS, PANEL, TRACE, WINDOWS

from barnardia.bench.annotation import JudgmentSession


@pytest.mark.parametrize("reports", [LEGACY, EXTERNAL], ids=["ranked", "external"])
def test_resume_saved_judgments(tmp_path: Path, reports: list[dict]) -> None:
    panel, left, right, answers = (tmp_path / key for key in ("panel", "left", "right", "answers"))
    panel.write_bytes(PANEL)
    for path, report in zip((left, right), reports, strict=True):
        path.write_bytes(json.dumps(report).encode())

    answers.write_bytes(json.dumps(ANSWERS).encode())
    session = JudgmentSession(panel, left, right, cutoff=3, answers=answers)
    assert session.training_windows(3) == (WINDOWS, {})

    # Each session exports the baseline order only. Check the other report as baseline too.
    reversed_session = JudgmentSession(panel, right, left, cutoff=3, answers=answers)
    expected = deepcopy(WINDOWS)
    original = WINDOWS[0]["candidates"]
    expected[0]["candidates"] = [original[i] for i in (1, 0, 2)]
    assert reversed_session.training_windows(3) == (expected, {})

    panel.write_bytes(PANEL + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        JudgmentSession(panel, left, right, cutoff=3, answers=answers)


@pytest.mark.parametrize(("version", "url", "digest", "elapsed"), ORIGINS)
def test_replay_saved_trace(version: str, url: str, digest: str, elapsed: int) -> None:
    trace = deepcopy(TRACE)
    call = trace["calls"][0]
    call["request_fingerprint"] = digest
    call["attempts"][0]["elapsed_ms"] = elapsed
    request = dict(trace["request"], calls=[call])
    options = dict(BARNARDIA_BASE_URL=url, BARNARDIA_MODEL="test", BARNARDIA_API_KEY="", BARNARDIA_TRACE="0")

    for verify in (False, True):
        request["verify_replay"] = verify
        assert cli_result("replay", request, **options) == trace["result"], version

    changed = run_cli("replay", dict(request, query="different", verify_replay=True), **options)
    assert changed.returncode == 1
    assert "fingerprint" in changed.stderr
