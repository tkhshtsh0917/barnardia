"""Check score reuse on a fixed shortlist."""

import pytest
import torch

from barnardia.rerank.scorers import cascade_scorer


@pytest.mark.parametrize(("weight", "expected"), [(0, [3, 1, 2, 0]), (0.8, [1, 3, 2, 0])])
def test_fusion_reuses_identical_finalists(weight, expected):
    calls = []

    def first(query, texts):
        calls.append(texts)
        return {"score": torch.tensor([-1e30, 7.0, 2.0, 5.0])}

    def final(query, texts):
        calls.append(texts)
        return {"score": torch.tensor([-1e20, 1e20])}

    score = cascade_scorer(first, final, 2, first_weight=weight)
    result = score("q", list("abcd"))["score"]

    assert result.argsort(descending=True).tolist() == expected
    assert calls == [list("abcd"), ["b", "d"]]


def test_constant_final_scores_and_short_panels():
    def first(query, texts):
        assert len(texts) == 3
        return {"score": torch.tensor([1.0, 0.0, 2.0])}

    def final(query, texts):
        return {"score": torch.ones(len(texts))}

    score = cascade_scorer(first, final, 2, first_weight=0.25)
    assert score("q", list("abc"))["score"].argmax().item() == 2
    assert score("q", ["a"])["score"].tolist() == [1.0]


@pytest.mark.parametrize("weight", [True, -1, 1, float("nan"), float("inf")])
def test_invalid_fusion_weight(weight):
    with pytest.raises(ValueError, match="weight"):
        cascade_scorer(None, None, 2, first_weight=weight)
