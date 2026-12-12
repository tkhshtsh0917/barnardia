"""Exercise the packaged runtime commands, including the replay contract."""

import json
import os
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer

from http_doubles import Handler


def run_cli(command: str, request: dict, **environment: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-m", "barnardia", command],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        env={**os.environ, **environment},
        check=False,
        timeout=20,
    )


def cli_result(command: str, request: dict, **environment: str) -> dict:
    completed = run_cli(command, request, **environment)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_fake_schedules_preserve_candidate_order(subtests) -> None:
    candidates = [{"id": str(i), "text": str(i)} for i in range(12)]
    for schedule, count, options in (
        ("deal", 4, {"quota": 1}),
        ("sliding", 12, {"stride": 1}),
        ("top_window", 3, {}),
        ("setwise", 3, {}),
        ("graph_pairwise", 3, {}),
        ("hierarchical_deal", 12, {"quota": 1}),
    ):
        with subtests.test(schedule=schedule):
            result = cli_result(
                "fake",
                dict(schedule=schedule, candidates=candidates[:count], window_size=3, top_k=2, **options),
            )
            assert result["ids"] == ["0", "1"]
            assert result["complete"]


def test_strict_request_and_budget_validation(subtests) -> None:
    candidate = {"id": "a", "text": "A"}
    request = {"candidates": [candidate], "window_size": 2, "quota": 1, "top_k": 1}
    inputs = (
        ({"candidates": [candidate, candidate]}, "unique"),
        ({"max_http_attempt": 1}, "unknown field"),
        ({"deadline": 10}, "unknown field"),
        ({"reservation": {"price": {}}}, "unknown field"),
        ({"reservation": {"pricing": {"budget": 10}}}, "unknown field"),
    )
    for change, message in inputs:
        with subtests.test(change=change):
            result = run_cli("fake", {**request, **change})
            assert result.returncode == 1
            assert message in result.stderr.lower()


def test_select_distinguishes_feasible_and_infeasible_budgets() -> None:
    request = {
        "method": "required_coverage",
        "candidates": [["a", 1], ["b", 0.99], ["c", 0.4]],
        "coverage": [[True, True, False], [False, False, True]],
        "token_costs": [3, 1, 3],
        "k": 2,
    }
    assert cli_result("select", {**request, "max_tokens": 4})["ids"] == ["b", "c"]
    assert cli_result("select", {**request, "max_tokens": 3})["ids"] is None


def test_rerank_and_verified_replay_agree() -> None:
    request = {
        "query": "original",
        "schedule": "top_window",
        "window_size": 2,
        "top_k": 2,
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
    }
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        environment = {
            "BARNARDIA_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
            "BARNARDIA_MODEL": "test",
            "BARNARDIA_API_KEY": "",
        }
        try:
            result = cli_result("rerank", request, **environment, BARNARDIA_TRACE="0")
            trace = cli_result("rerank", request, **environment, BARNARDIA_TRACE="1")
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert result["ids"] == ["b", "a"]
    assert trace["result"] == result
    replay = {**request, "calls": trace["calls"], "verify_replay": True}
    assert cli_result("replay", replay, **environment) == result

    changed = run_cli("replay", {**replay, "query": "different"}, **environment)
    assert changed.returncode == 1
    assert "fingerprint" in changed.stderr


def test_installed_package_uses_the_unified_imports() -> None:
    code = (
        "from importlib.util import find_spec; "
        "from barnardia import Reranker; "
        "from barnardia.train import EncoderConfig, TransformerEncoder; "
        "assert all(find_spec(name) is None for name in "
        "('barnardia_runtime', 'barnardia_training', 'barnardia.training'))"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True, timeout=20)
