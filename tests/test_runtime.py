"""HTTP request rendering, input validation, and provider responses."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import ThreadingHTTPServer

import pytest
from http_doubles import (
    FirstTokenHandler,
    InvalidThenValidHandler,
    PartialHandler,
    TokenizeHandler,
)

from barnardia import (
    Reranker,
)


def test_sync_async_and_validation(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        "window_size": 4,
        "quota": 1,
        "top_k": 2,
    }

    result = ranker.rerank(request)
    asynchronous = asyncio.run(ranker.arerank(request))

    assert result["result"]["ids"] == ["b", "a"]
    assert asynchronous["result"] == result["result"]

    request["candidates"][1]["id"] = "a"
    with pytest.raises(ValueError, match="unique"):
        ranker.rerank(request)


def test_unknown_budget_fields_are_rejected(runtime_server, subtests) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "candidates": [{"id": "a", "text": "A"}],
        "window_size": 2,
        "quota": 1,
        "top_k": 1,
    }
    reservation = {
        "input_per_attempt": 1,
        "output_per_attempt": 1,
        "max_input": 10,
        "max_output": 10,
    }
    for fields, unknown in [
        ({"deadline": 1}, "deadline"),
        ({"max_http_attempt": 1}, "max_http_attempt"),
        ({"reservation": {**reservation, "price": {}}}, "price"),
        (
            {
                "reservation": {
                    **reservation,
                    "pricing": {
                        "input_per_million": 1,
                        "output_per_million": 1,
                        "max_cost": 10,
                        "budget": 20,
                    },
                }
            },
            "budget",
        ),
    ]:
        with subtests.test(unknown=unknown), pytest.raises(ValueError, match=f"unknown field `{unknown}`"):
            ranker.rerank({**request, **fields})


def test_vllm_preflight_binding() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), TokenizeHandler)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        origin = f"http://127.0.0.1:{server.server_port}"
        ranker = Reranker(f"{origin}/v1", "test")
        request = {
            "query": "question",
            "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
            "window_size": 4,
            "quota": 1,
            "top_k": 2,
            "vllm_tokenize": {
                "url": f"{origin}/tokenize",
                "max_context_tokens": 1026,
                "max_preflight_attempts": 1,
            },
        }
        result = ranker.rerank(request)
        assert result["result"]["complete"]
        assert result["reservations"]["preflight_attempts"] == 1
        assert result["calls"][0]["preflight"]["count"]["count"] == 2
        assert server.tokenize_request["messages"] == server.last_request["messages"]
        parallel = {
            **request,
            "candidates": [{"id": str(i), "text": str(i)} for i in range(4)],
            "window_size": 2,
            "max_concurrency": 2,
        }
        limited = ranker.rerank(parallel)
        assert not limited["result"]["complete"]
        assert limited["reservations"]["preflight_attempts"] == 1
        assert sum(bool(call["preflight"] and call["preflight"]["sent"]) for call in limited["calls"]) == 1
        assert any(
            call["preflight"] and call["preflight"]["error"] == "preflight attempt budget exhausted"
            for call in limited["calls"]
        )
        request["vllm_tokenize"]["url"] = "http://example.com/tokenize"
        with pytest.raises(ValueError, match="origin|host"):
            ranker.rerank(request)
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_provider_options_and_empty_query(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        "window_size": 2,
        "quota": 1,
        "top_k": 2,
        "structured": False,
        "max_tokens": 42,
        "timeout_ms": 5000,
        "reservation": {
            "input_per_attempt": 1000,
            "output_per_attempt": 42,
            "max_input": 1000,
            "max_output": 42,
        },
    }

    execution = ranker.rerank(request)

    assert execution["result"]["ids"] == ["b", "a"]
    assert execution["reservations"]["input_tokens"] == 1000
    assert len(execution["calls"][0]["request_fingerprint"]) == 64
    assert not execution["reservations"]["cost_available"]
    assert execution["usage_summary"]["unknown_total_attempts"] == 1
    assert runtime_server.last_request["max_tokens"] == 42
    assert "response_format" not in runtime_server.last_request
    body_length = runtime_server.last_request_length
    request["max_request_bytes"] = body_length
    assert ranker.rerank(request)["result"]["complete"]
    request["max_request_bytes"] = body_length - 1
    rejected = ranker.rerank(request)
    assert not rejected["result"]["complete"]
    assert not rejected["calls"][0]["sent"]
    assert rejected["reservations"]["attempts"] == 0
    assert "request byte limit exceeded" in rejected["result"]["reason"]
    request["max_request_bytes"] = body_length
    request["reservation"]["pricing"] = {
        "input_per_million": 1_000_000,
        "output_per_million": 1_000_000,
        "max_cost": 1042,
    }
    priced = ranker.rerank(request)
    assert priced["result"]["complete"]
    assert priced["reservations"]["cost_nanounits"] == 1042
    assert priced["reservations"]["cost_available"]
    request["reservation"]["pricing"]["max_cost"] = 1041
    priced_rejection = ranker.rerank(request)
    assert not priced_rejection["calls"][0]["sent"]
    assert "cost reservation budget exhausted" in priced_rejection["result"]["reason"]
    request["reservation"]["pricing"]["max_cost"] = 1042
    request["max_response_bytes"] = 1
    oversized = ranker.rerank(request)
    assert not oversized["result"]["complete"]
    assert oversized["calls"][0]["sent"]
    assert "response byte limit exceeded" in oversized["result"]["reason"]
    request["query"] = "  "
    with pytest.raises(ValueError, match="query is required"):
        ranker.rerank(request)


def test_first_token_request() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FirstTokenHandler)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test")
        request = {
            "query": "question",
            "window_size": 2,
            "quota": 1,
            "top_k": 2,
            "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
            "request_profile": {"first_tokens": ["A", "B"], "first_token_ids": [32, 33]},
        }
        result = ranker.rerank(request)
        assert result["result"]["ids"] == ["b", "a"]
        assert server.last_request["max_tokens"] == 1
        assert "top_logprobs" not in server.last_request
        assert server.last_request["logprob_token_ids"] == [32, 33]
        assert server.last_request["return_tokens_as_token_ids"]
        assert "response_format" not in server.last_request
        candidates = json.loads(server.last_request["messages"][1]["content"])["candidates"]
        assert [candidate["id"] for candidate in candidates] == ["A", "B"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_retry_invalid_ranking() -> None:
    InvalidThenValidHandler.calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), InvalidThenValidHandler)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test")
        request = {
            "query": "question",
            "window_size": 2,
            "quota": 1,
            "top_k": 2,
            "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
            "max_retries": 1,
            "request_profile": {"retry_invalid_ranking": True},
        }
        execution = ranker.rerank(request)
        assert execution["result"]["complete"]
        assert execution["result"]["ids"] == ["b", "a"]
        assert len(execution["calls"][0]["attempts"]) == 2
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_chat_request_profile(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "window_size": 2,
        "quota": 1,
        "top_k": 2,
        "max_tokens": 128,
        "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        "request_profile": {"omit_temperature": True, "max_completion_tokens": True},
    }

    result = ranker.rerank(request)

    assert result["result"]["complete"]
    assert "temperature" not in runtime_server.last_request
    assert "max_tokens" not in runtime_server.last_request
    assert runtime_server.last_request["max_completion_tokens"] == 128
    temperature = ranker.rerank(
        {**request, "request_profile": {"temperature": 0.2, "enable_thinking": False}}
    )
    assert temperature["result"]["complete"]
    assert runtime_server.last_request["temperature"] == 0.2
    assert runtime_server.last_request["chat_template_kwargs"] == {"enable_thinking": False}
    schema = ranker.rerank({**request, "request_profile": {"omit_schema_unique_items": True}})
    assert schema["result"]["complete"]
    ranking_schema = runtime_server.last_request["response_format"]["json_schema"]["schema"]["properties"][
        "ranking"
    ]
    assert "uniqueItems" not in ranking_schema
    invalid = ranker.rerank({**request, "request_profile": {"temperature": 2.1}})
    assert not invalid["calls"][0]["sent"]
    conflict = ranker.rerank({**request, "request_profile": {"temperature": 0.2, "omit_temperature": True}})
    assert not conflict["calls"][0]["sent"]
    with pytest.raises(ValueError, match="unknown field"):
        ranker.rerank({**request, "request_profile": {"unknown": True}})


def test_truncation_is_visible_in_window_and_request(runtime_server) -> None:
    ranker = Reranker(f"http://127.0.0.1:{runtime_server.server_port}/v1", "test")
    request = {
        "query": "question",
        "schedule": "top_window",
        "window_size": 2,
        "top_k": 2,
        "truncate_candidate_chars": 3,
        "candidates": [{"id": "a", "text": "東京駅前"}, {"id": "b", "text": "京都"}],
    }

    execution = ranker.rerank(request)

    assert execution["calls"][0]["window"]["candidates"][0]["text"] == "東京駅"
    content = json.loads(runtime_server.last_request["messages"][1]["content"])
    assert content["candidates"][0]["text"] == "東京駅"
    assert request["candidates"][0]["text"] == "東京駅前"


def test_partial_best_effort_is_explicitly_incomplete() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), PartialHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        ranker = Reranker(f"http://127.0.0.1:{server.server_port}/v1", "test")
        request = {
            "query": "question",
            "schedule": "top_window",
            "window_size": 2,
            "top_k": 2,
            "candidates": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
        }
        assert ranker.rerank(request)["result"]["ids"] == ["a", "b"]
        execution = ranker.rerank({**request, "best_effort": True})
        assert not execution["result"]["complete"]
        assert execution["result"]["ids"] == ["b", "a"]
        assert execution["result"]["provenance"] == ["PartialWindow", "RetrievalOrder"]
        assert execution["calls"][0]["observation"] == {"Partial": ["b"]}
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
