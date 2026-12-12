import json
from unittest.mock import Mock

import pytest
import torch

from barnardia.rerank.scorers import cascade_scorer
from barnardia.serve.cross_encoder import CrossEncoder, PermutationRanker


def body(documents):
    return {"messages": [{"content": json.dumps({"question": "question", "candidates": documents})}]}


def test_cascade_reuses_frozen_shortlist_and_stable_ties():
    stages = []

    def first(query, texts):
        stages.append(("first", query, texts))
        return {"score": torch.tensor([1.0, 2.0, 2.0, 3.0])}

    def final(query, texts):
        stages.append(("final", query, texts))
        return {"score": torch.tensor([0.0, 0.0])}

    ranker = PermutationRanker(cascade_scorer(first, final, 2))
    request = body([{"id": str(i), "text": c} for i, c in enumerate("abcd")])

    assert ranker.rank(request) == ["1", "3", "2", "0"]
    assert stages == [("first", "question", list("abcd")), ("final", "question", ["b", "d"])]


@pytest.mark.parametrize(
    ("docs", "error"),
    [
        ([{"id": "a", "text": "a"}] * 2, "distinct nonempty string IDs"),
        ([{"id": [], "text": "example"}], "string IDs"),
        ([{"id": "a", "text": 42}], "document text strings"),
        ([], "1–100 candidates"),
    ],
)
def test_invalid_candidates_never_reach_model(docs, error):
    def scorer(*_):
        pytest.fail("invalid input reached scorer")

    ranker = PermutationRanker(scorer)
    with pytest.raises(ValueError, match=error):
        ranker.rank(body(docs))


def test_preloaded_model_constructor_preserves_original_scoring():
    tokenizer = Mock(return_value={"input_ids": torch.tensor([[1], [2]])})
    model = Mock()
    model.eval.return_value = model
    model.return_value.logits = torch.tensor([[0.0], [1.0]])
    ranker = CrossEncoder(model, tokenizer, 12)
    request = body([{"id": "a", "text": "first"}, {"id": "b", "text": "second"}])

    assert ranker.rank(request) == ["b", "a"]
    tokenizer.assert_called_once_with(
        ["question"] * 2,
        ["first", "second"],
        max_length=12,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    model.eval.assert_called_once_with()
