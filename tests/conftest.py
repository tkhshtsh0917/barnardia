"""Shared pytest fixtures for the installed runtime."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer
from importlib import import_module
from pathlib import Path

import pytest
from http_doubles import Handler


@pytest.fixture
def decoder_recipe(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/decoder"))
    return mx, import_module("first_objectives"), import_module("qwen35_first")


@pytest.fixture(scope="module")
def runtime_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
