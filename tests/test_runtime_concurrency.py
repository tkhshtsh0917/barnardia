"""Connection reuse, cancellation, and shared concurrency limits."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from http.server import ThreadingHTTPServer

import pytest
from http_doubles import (
    CancelHandler,
    KeepAliveHandler,
    SlowHandler,
)

from barnardia import (
    Reranker,
)


def test_sync_method_rejects_running_event_loop(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")

    async def run() -> None:
        with pytest.raises(RuntimeError, match="use await arerank"):
            ranker.rerank({})

    asyncio.run(run())


def test_reuses_http_connection() -> None:
    KeepAliveHandler.ports = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test")
        request = {
            "query": "question",
            "window_size": 2,
            "quota": 1,
            "top_k": 2,
            "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        }
        assert ranker.rerank(request)["result"]["complete"]
        assert ranker.rerank(request)["result"]["complete"]
        assert len(KeepAliveHandler.ports) == 2
        assert KeepAliveHandler.ports[0] == KeepAliveHandler.ports[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_shared_limit_respects_waiting_query_deadline() -> None:
    SlowHandler.entered.clear()
    SlowHandler.calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test", max_inflight=1)
        request = {
            "query": "question",
            "window_size": 2,
            "quota": 1,
            "top_k": 2,
            "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(ranker.rerank, request)
            assert SlowHandler.entered.wait(2)
            second = ranker.rerank({**request, "deadline_ms": 50})
            assert not second["result"]["complete"]
            assert second["calls"][0]["sent"] is False
            assert second["reservations"]["attempts"] == 0
            assert first.result()["result"]["complete"]
        assert SlowHandler.calls == 1
        with pytest.raises(ValueError, match="max_inflight must be positive"):
            Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test", max_inflight=0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_async_cancellation_releases_shared_permit() -> None:
    CancelHandler.entered.clear()
    CancelHandler.release.clear()
    CancelHandler.calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), CancelHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test", max_inflight=1)
        request = {
            "query": "question",
            "window_size": 2,
            "quota": 1,
            "top_k": 2,
            "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        }

        async def run() -> None:
            first = asyncio.create_task(ranker.arerank(request))
            assert await asyncio.to_thread(CancelHandler.entered.wait, 2)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = await ranker.arerank({**request, "deadline_ms": 1000})
            assert second["result"]["complete"]
            assert CancelHandler.calls == 2

        asyncio.run(run())
    finally:
        CancelHandler.release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def test_async_cancellation_while_waiting_does_not_send() -> None:
    CancelHandler.entered.clear()
    CancelHandler.release.clear()
    CancelHandler.calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), CancelHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test", max_inflight=1)
        request = {
            "query": "question",
            "window_size": 2,
            "quota": 1,
            "top_k": 2,
            "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        }

        async def run() -> None:
            first = asyncio.create_task(ranker.arerank(request))
            assert await asyncio.to_thread(CancelHandler.entered.wait, 2)
            second = asyncio.create_task(ranker.arerank(request))
            await asyncio.sleep(0.1)
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            CancelHandler.release.set()
            assert (await first)["result"]["complete"]
            assert (await ranker.arerank(request))["result"]["complete"]
            assert CancelHandler.calls == 2

        asyncio.run(run())
    finally:
        CancelHandler.release.set()
        server.shutdown()
        server.server_close()
        thread.join()
