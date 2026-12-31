"""Count generation attempts separately from windows in installed benchmark reports."""

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from http_doubles import Handler

from barnardia.cli import main


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_bench_limits_retries_and_keeps_unknown_usage(tmp_path: Path, monkeypatch, budget: int) -> None:
    attempts = []

    class RetryOnce(Handler):
        def do_POST(self) -> None:
            attempts.append(self.path)
            if len(attempts) == 1:
                self.send_error(429, "sensitive upstream message")
                return

            super().do_POST()

    monkeypatch.delenv("BARNARDIA_API_KEY", raising=False)
    panel = tmp_path / "panel.jsonl"
    docs = [{"id": str(i), "text": "private passage", "gain": i} for i in range(2)]
    panel.write_text(json.dumps({"id": "q1", "query": "private query", "candidates": docs}) + "\n")
    out = tmp_path / "out"

    with ThreadingHTTPServer(("127.0.0.1", 0), RetryOnce) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            main(
                [
                    "bench",
                    "--kind",
                    "endpoint",
                    "--model",
                    "test",
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "--max-http-attempts",
                    str(budget),
                    "--max-retries",
                    "1",
                    "--max-calls",
                    "1",
                    "--output",
                    str(out),
                    str(panel),
                ]
            )
        finally:
            server.shutdown()
            thread.join()

    text = (out / "panel.json").read_text()
    assert "private" not in text
    assert "sensitive" not in text
    row = json.loads(text)["rows"][0]
    assert len(attempts) == row["http_attempts"] == budget
    assert row["usage_summary"]["unknown_total_attempts"] == budget
    assert row["recorded_windows"] == 1
    assert row["result"]["complete"] == (budget == 2)
