"""Check endpoint limits through the public CLI and the service request boundary."""

import io
import json
from pathlib import Path

import pytest

from barnardia.cli import main
from barnardia.serve import RankingService

LIMITS = {
    "max_inflight": 3,
    "max_concurrency": 2,
    "max_calls": 7,
    "max_http_attempts": 9,
    "deadline_ms": 5000,
    "timeout_ms": 1000,
    "max_retries": 1,
}
FLAGS = [v for key, value in LIMITS.items() for v in ("--" + key.replace("_", "-"), str(value))]
REQUEST = {"query": "q", "candidates": [{"id": "a", "text": "private"}]}


@pytest.mark.parametrize("command", ["rerank", "serve", "bench"])
def test_client_and_query_limits_are_separate(command: str, monkeypatch, tmp_path: Path) -> None:
    """All three commands should pass the same limits, with only the client sharing a permit pool."""
    seen = []

    class Client:
        def __init__(self, *args, max_inflight: int) -> None:
            assert max_inflight == 3

        def rerank(self, request: dict) -> dict:
            seen.append(request)
            return {"result": {"ids": ["a"], "complete": True}, "calls": [{"attempts": [{}, {}]}]}

    monkeypatch.setattr("barnardia.rerank.backend.Reranker", Client)
    args = [command, "--model", "test", "--base-url", "http://localhost", *FLAGS]
    if command == "rerank":
        main([*args, "--query", "q", "--candidate", "private"])
    elif command == "serve":
        monkeypatch.setattr("barnardia.serve.http.serve", lambda service, *_: service(REQUEST))
        main(args)
    else:
        panel = tmp_path / "panel.jsonl"
        panel.write_text(
            json.dumps({**REQUEST, "id": "q1", "candidates": [dict(REQUEST["candidates"][0], gain=1)]})
        )
        output = tmp_path / "out"
        main([*args, "--kind", "endpoint", "--output", str(output), str(panel)])

        text = (output / "panel.json").read_text()
        assert "private" not in text
        report = json.loads(text)
        assert report["endpoint_limits"] == LIMITS
        assert report["rows"][0]["http_attempts"] == 2
        assert report["rows"][0]["recorded_windows"] == 1

    assert len(seen) == 1
    assert "max_inflight" not in seen[0]
    assert {k: seen[0][k] for k in LIMITS if k != "max_inflight"} == {
        k: v for k, v in LIMITS.items() if k != "max_inflight"
    }


@pytest.mark.parametrize("field", LIMITS)
def test_no_request_override(field: str, monkeypatch) -> None:
    service = RankingService(lambda req: req, {"max_calls": 1})
    with pytest.raises(ValueError, match="expected query"):
        service({**REQUEST, field: 999})

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({**REQUEST, field: 999})))
    with pytest.raises(SystemExit) as error:
        main(["rerank", *FLAGS])
    assert error.value.code == 2


@pytest.mark.parametrize("flag", ["--max-inflight", "--timeout-ms", "--max-concurrency", "--deadline-ms"])
@pytest.mark.parametrize("value", ["0", "-1", str(2**64)])
def test_invalid_limit_rejected_before_serving(flag: str, value: str) -> None:
    with pytest.raises(SystemExit) as error:
        main(["serve", flag, value])
    assert error.value.code == 2


@pytest.mark.parametrize("model", ["--head", "--cross-encoder"])
def test_reject_unused_limits(model: str) -> None:
    with pytest.raises(SystemExit) as error:
        main(["serve", model, "unused", "--max-calls", "1"])
    assert error.value.code == 2


@pytest.mark.parametrize("field", LIMITS)
def test_duplicate_flags_do_not_relax_a_limit(field: str) -> None:
    with pytest.raises(SystemExit) as error:
        main(["rerank", "--query", "q", "--candidate", "a", *FLAGS, "--" + field.replace("_", "-"), "99"])
    assert error.value.code == 2


def test_duplicate_json_limit_rejected_before_client_creation(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO('{"max_calls": 0, "max_calls": 99}'))
    with pytest.raises(SystemExit) as error:
        main(["rerank"])
    assert error.value.code == 1
    assert "duplicate field" in capsys.readouterr().err


@pytest.mark.parametrize("model", ["--head", "--cross-encoder"])
def test_local_json_rejects_limits_before_loading_model(model: str, monkeypatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({**REQUEST, "max_calls": 0})))
    with pytest.raises(SystemExit) as error:
        main(["rerank", model, "unused"])
    assert error.value.code == 2
