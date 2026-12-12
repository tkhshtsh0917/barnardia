"""Tests for candidate identity and score artifacts."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from barnardia.bench import scheduled
from barnardia.bench.models import score_panel
from barnardia.rerank.scorers import cascade_scorer, embedding_scorer
from barnardia.train import EncoderConfig
from barnardia.train.features.panels import load_panel


@pytest.fixture
def judged_row():
    return {
        "id": "q",
        "query": "質問",
        "candidates": [
            {"id": "b", "text": "先頭", "gain": None},
            {"id": "a", "text": "次", "gain": 1},
        ],
    }


def load_rows(rows):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "panel.jsonl"
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        path.write_bytes(raw)
        return load_panel(path), hashlib.sha256(raw).hexdigest()


def test_preserves_order_and_digest_without_exposing_judgments(judged_row):
    (rows, digest), expected = load_rows([judged_row])

    assert digest == expected

    def scorer(query, texts):
        assert (query, texts) == ("質問", ["先頭", "次"])
        return {"score": torch.tensor([0.1, 0.2])}

    result = score_panel(rows, digest, scorer)
    assert result["panel_sha256"] == expected
    assert result["rows"][0]["ids"] == ["b", "a"]
    assert result["rows"][0]["scores"]["score"][1] > 0.1


def test_rejects_duplicate_questions_and_candidates(judged_row):
    with pytest.raises(ValueError, match="unique question"):
        load_rows([judged_row, judged_row])
    judged_row["candidates"].append(judged_row["candidates"][0])
    with pytest.raises(ValueError, match="unique, nonempty candidates"):
        load_rows([judged_row])


def test_rejects_nonfinite_scores(judged_row):
    with pytest.raises(ValueError, match="invalid scores"):
        score_panel([judged_row], "digest", lambda *_: {"x": torch.tensor([0, torch.nan])})


def test_endpoint_benchmark_builds_one_request_at_a_time(tmp_path, monkeypatch, judged_row):
    panel = tmp_path / "panel.jsonl"
    panel.write_text(
        "".join(json.dumps(dict(judged_row, id=query, query=query)) + "\n" for query in ("1", "2"))
    )
    events = []
    build = scheduled.ranking_request

    def prepare(query, options):
        events.append(("prepare", query["id"]))
        return build(query, options)

    def rerank(request):
        events.append(("rerank", request["query"]))
        return {"result": {"ids": ["a", "b"], "complete": True}}

    client = SimpleNamespace(rerank=rerank)
    monkeypatch.setattr(scheduled, "ranking_request", prepare)
    monkeypatch.setattr(scheduled, "endpoint", lambda *_: client)

    scheduled.main(["--kind", "endpoint", "--output", str(tmp_path / "out"), str(panel)])

    assert events == [("prepare", "1"), ("rerank", "1"), ("prepare", "2"), ("rerank", "2")]


def test_cascade_reranks_only_shortlist_and_preserves_the_tail():
    def first(query, texts):
        assert texts == ["a", "b", "c", "d", "e"]
        return {"score": torch.tensor([1, 4, 0, 4, 2])}

    def final(query, texts):
        assert texts == ["b", "d"]
        return {"score": torch.tensor([0, 1])}

    scores = cascade_scorer(first, final, 2)("query", ["a", "b", "c", "d", "e"])

    assert scores["score"].argsort(descending=True).tolist() == [3, 1, 4, 0, 2]


def test_cascade_skips_first_stage_when_all_documents_fit():
    def first(*args):
        pytest.fail("the first stage adds work without narrowing the panel")

    def final(query, texts):
        assert texts == ["a", "b"]
        return {"score": torch.tensor([1, 0])}

    scores = cascade_scorer(first, final, 2)("query", ["a", "b"])

    assert scores["score"].tolist() == [1, 0]


def test_rejects_heads_that_would_overwrite_another_score(subtests) -> None:
    expected_errors = (
        ([Path("cosine.pt")], "cosine is reserved"),
        ([Path("first/head.pt"), Path("second/head.pt")], "head names must be unique"),
    )

    with patch("barnardia.rerank.scorers.torch.load") as load_checkpoint:
        for checkpoints, expected in expected_errors:
            with subtests.test(checkpoints=checkpoints), pytest.raises(ValueError, match=expected):
                embedding_scorer(Path("synthetic"), "cpu", checkpoints)

    load_checkpoint.assert_not_called()


def test_unconfigured_embedding_baseline_uses_no_model_specific_prefixes() -> None:
    with patch("barnardia.rerank.scorers.TransformerEncoder") as encoder:
        embedding_scorer(Path("synthetic"), "cpu", [])

    assert encoder.call_args.args[1] == EncoderConfig()
