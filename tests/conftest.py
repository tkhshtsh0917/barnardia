"""Shared pytest fixtures for the installed runtime."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer

import pytest
from http_doubles import Handler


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
