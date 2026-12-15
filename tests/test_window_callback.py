"""Check real window callbacks and the quality denominator used by bench."""

import pytest

from barnardia import WindowReranker
from barnardia.bench import summarize


def test_deal_uses_two_hands_and_one_final():
    windows = []

    def rerank(query, pairs):
        assert query == "q"
        windows.append([key for key, _ in pairs])
        return sorted((key for key, _ in pairs), reverse=True)

    request = {
        "query": "q",
        "window_size": 2,
        "quota": 1,
        "top_k": 2,
        "candidates": [{"id": key, "text": key} for key in "abcd"],
    }
    result = WindowReranker(rerank).rerank(request)
    assert result["ids"] == ["d", "c"]
    assert len(windows) == 3
    assert sorted(windows[-1]) == ["c", "d"]


def test_benchmark_counts_only_queries_with_judged_positives():
    panel = [
        {"candidates": [{"id": "a", "gain": 0}, {"id": "b", "gain": 1}]},
        {"candidates": [{"id": "c", "gain": None}]},
    ]
    rows = [{"seconds": 0.02, "scores": {"head": [3, 2]}}, {"seconds": 0.04, "scores": {"head": [1]}}]
    result = summarize(panel, {"rows": rows})
    assert result["methods"]["head"]["evaluated_queries"] == 1
    assert result["methods"]["head"]["ndcg_at_10"] == pytest.approx(0.6309297536, abs=5e-8, rel=0)
    assert result["latency_ms"] == {"p50": 30, "p95": 40}


@pytest.mark.parametrize("error", [RuntimeError("cannot inference"), ValueError("invalid model state")])
def test_callback_propagates_the_original_python_error(error):
    def rerank(query, pairs):
        raise error

    request = {
        "query": "q",
        "candidates": [{"id": "a", "text": "A"}],
        "window_size": 2,
        "quota": 1,
        "top_k": 1,
    }
    with pytest.raises(type(error)) as caught:
        WindowReranker(rerank).rerank(request)

    assert caught.value is error
    assert caught.value.__traceback__.tb_next is not None


@pytest.mark.parametrize(
    ("size", "fits"), [(20, True), (21, False), (40, False), (41, True), (100, True), (101, False)]
)
def test_fixed_deal_candidate_counts_from_the_guide(size, fits):
    request = {
        "query": "q",
        "schedule": "deal",
        "window_size": 20,
        "quota": 4,
        "top_k": 10,
        "candidates": [{"id": str(i), "text": "doc"} for i in range(size)],
    }
    ranker = WindowReranker(lambda query, pairs: [identifier for identifier, _ in pairs])
    if fits:
        assert ranker.rerank(request)["complete"]
    else:
        with pytest.raises(ValueError, match="quota cannot fit or satisfy the final window"):
            ranker.rerank(request)


def test_record_and_replay_preserve_local_window_order():
    request = {
        "query": "private question",
        "candidates": [{"id": key, "text": "private passage"} for key in "abcd"],
        "schedule": "deal",
        "window_size": 2,
        "quota": 1,
        "top_k": 2,
    }
    ranker = WindowReranker(lambda query, pairs: [key for key, _ in reversed(pairs)])
    recorded = ranker.record(request)
    trace = recorded["trace"]

    assert "private" not in str(trace)
    assert len(trace["calls"]) == 3
    assert WindowReranker.replay(request, trace) == recorded["result"] == ranker.rerank(request)

    with pytest.raises(ValueError, match="request"):
        WindowReranker.replay({**request, "query": "changed"}, trace)
    with pytest.raises(ValueError, match="unused"):
        WindowReranker.replay(request, {**trace, "calls": trace["calls"] * 2})
    with pytest.raises(ValueError, match="window"):
        WindowReranker.replay(request, {**trace, "calls": trace["calls"][1:]})

    trace["calls"][0]["ids"] = ["a", "a"]
    with pytest.raises(ValueError, match="permutation"):
        WindowReranker.replay(request, trace)


def test_record_rejects_unreplayable_permutation():
    request = {
        "query": "question",
        "candidates": [{"id": key, "text": key} for key in "abcd"],
        "schedule": "deal",
        "window_size": 2,
        "quota": 1,
        "top_k": 2,
    }
    with pytest.raises(ValueError, match="permutation"):
        WindowReranker(lambda query, pairs: ["a", "a"]).record(request)
