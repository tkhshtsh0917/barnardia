"""Rust schedules as observed from the installed Python binding."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer

import pytest
from http_doubles import (
    VariableHandler,
)

from barnardia import (
    Reranker,
)


def test_sliding_without_deal_quota(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "schedule": "sliding",
        "stride": 1,
        "candidates": [
            {"id": "a", "text": "A"},
            {"id": "b", "text": "B"},
            {"id": "c", "text": "C"},
        ],
        "window_size": 2,
        "top_k": 3,
    }

    result = ranker.rerank(request)

    assert result["result"]["ids"] == ["c", "a", "b"]
    assert len(result["calls"]) == 2

    request["schedule"] = "deal"
    with pytest.raises(ValueError, match="quota is required for deal"):
        ranker.rerank(request)


def test_fixed_deal_final_shares_preliminary_attempt_budget() -> None:
    request = {
        "schedule": "deal",
        "query": "question",
        "candidates": [{"id": candidate, "text": candidate.upper()} for candidate in "abcd"],
        "window_size": 2,
        "quota": 1,
        "top_k": 2,
        "max_calls": 3,
        "max_http_attempts": 3,
        "deadline_ms": 15000,
    }
    with ThreadingHTTPServer(("127.0.0.1", 0), VariableHandler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test")
            ranked = ranker.rerank(request)
            assert ranked["result"]["complete"]
            assert set(ranked["result"]["ids"]) == {"c", "d"}
            assert [call["sent"] for call in ranked["calls"]] == [True] * 3

            limited = ranker.rerank({**request, "max_http_attempts": 2})
            assert not limited["result"]["complete"]
            assert limited["result"]["ids"] == ["a", "b"]
            assert "attempt budget" in limited["result"]["reason"]
            assert [call["sent"] for call in limited["calls"]] == [True, True, False]
        finally:
            server.shutdown()
            worker.join()


def test_deal_repair() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), VariableHandler)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test")
        request = {
            "query": "question",
            "window_size": 4,
            "quota": 1,
            "top_k": 2,
            "repair_window_size": 4,
            "max_concurrency": 1,
            "candidates": [{"id": str(i), "text": str(i)} for i in range(8)],
        }
        result = ranker.rerank(request)
        assert result["result"]["complete"]
        assert len(result["calls"]) == 4
        assert len(result["calls"][-1]["window"]["candidates"]) == 4
        limited = ranker.rerank({**request, "max_calls": 3})
        assert not limited["result"]["complete"]
        assert not limited["calls"][-1]["sent"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_top_window(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "schedule": "top_window",
        "window_size": 2,
        "top_k": 2,
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}, {"id": "c", "text": "C"}],
    }

    execution = ranker.rerank(request)

    assert execution["result"]["ids"] == ["b", "a"]
    assert len(execution["calls"]) == 1
    request["top_k"] = 3
    with pytest.raises(ValueError, match="top_k exceeds"):
        ranker.rerank(request)


def test_finalist_order_and_legacy_mode() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), VariableHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test")
        request = {
            "query": "question",
            "window_size": 4,
            "quota": 2,
            "top_k": 4,
            "candidates": [{"id": str(i), "text": str(i)} for i in range(8)],
        }
        current = ranker.rerank(request)
        legacy = ranker.rerank({**request, "final_order": "by_hand"})
        assert [c["id"] for c in current["calls"][-1]["window"]["candidates"]] == ["6", "7", "4", "5"]
        assert [c["id"] for c in legacy["calls"][-1]["window"]["candidates"]] == ["6", "4", "7", "5"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_hierarchical_deal_three_rounds() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), VariableHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test")
        request = {
            "query": "question",
            "schedule": "hierarchical_deal",
            "window_size": 3,
            "quota": 1,
            "top_k": 2,
            "max_concurrency": 2,
            "candidates": [{"id": str(i), "text": str(i)} for i in range(12)],
        }
        execution = ranker.rerank(request)
        assert execution["result"]["complete"]
        assert execution["result"]["ids"] == ["11", "10"]
        assert len(execution["calls"]) == 7
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_setwise_tournament(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "schedule": "setwise",
        "window_size": 2,
        "top_k": 2,
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}, {"id": "c", "text": "C"}],
    }

    execution = ranker.rerank(request)

    assert execution["result"]["ids"] == ["c", "b"]
    assert execution["result"]["complete"]
    assert len(execution["calls"]) == 3


def test_graph_pairwise(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "schedule": "graph_pairwise",
        "window_size": 2,
        "top_k": 2,
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}, {"id": "c", "text": "C"}],
    }

    execution = ranker.rerank(request)

    assert execution["result"]["ids"] == ["c", "b"]
    assert execution["result"]["complete"]
    assert len(execution["calls"]) == 2
    request["window_size"] = 1
    with pytest.raises(ValueError, match="window_size of at least two"):
        ranker.rerank(request)


def test_blitz_schedule(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "schedule": "blitz",
        "window_size": 2,
        "top_k": 1,
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}, {"id": "c", "text": "C"}],
    }

    execution = ranker.rerank(request)

    assert execution["result"]["complete"]
    assert execution["result"]["ids"] == ["b"]
    assert len(execution["calls"]) == 2


def test_blitz_parallel_cover(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "schedule": "blitz",
        "window_size": 2,
        "top_k": 1,
        "parallel_cover": True,
        "max_concurrency": 2,
        "candidates": [
            {"id": "a", "text": "A"},
            {"id": "b", "text": "B"},
            {"id": "c", "text": "C"},
            {"id": "d", "text": "D"},
        ],
    }

    execution = ranker.rerank(request)

    assert execution["result"]["complete"]
    assert execution["result"]["ids"] == ["d"]
    assert len(execution["calls"]) == 3
