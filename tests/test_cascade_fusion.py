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


def test_retrieval_prior_changes_only_selection():
    calls = []

    def first(query, texts):
        return {"score": torch.tensor([1.0, 1.1, 1.2])}

    def final(query, texts):
        calls.append(texts)
        return {"score": torch.zeros(2)}

    run = cascade_scorer(first, final, 2, retrieval_weight=0.25, first_weight=0.5)
    result = run("q", ["a", "b", "c"])
    assert calls == [["a", "b"]]
    assert result["score"].argsort(descending=True).tolist() == [1, 0, 2]


@pytest.mark.parametrize("weight", [-1.0, float("inf"), float("nan"), True])
def test_invalid_retrieval_weight(weight):
    with pytest.raises(ValueError, match="retrieval weight"):
        cascade_scorer(None, None, 2, retrieval_weight=weight)


@pytest.mark.parametrize("value", ["nan", "inf", "-0.1", "0.2"])
def test_invalid_retrieval_weight_options(value):
    import argparse

    from barnardia.rerank.cascade_options import add_weights, validate_weights

    parser = argparse.ArgumentParser()
    parser.add_argument("--final-model")
    add_weights(parser)
    args = parser.parse_args(["--retrieval-weight", value])
    if value != "0.2":
        args.final_model = "final"

    with pytest.raises(SystemExit):
        validate_weights(parser, args)


def test_retrieval_tail_uses_adjusted_scores_and_stable_ties():
    def first(query, texts):
        # Ranks 1, 2 and 4 tie after subtracting log2(rank).
        return {"score": torch.tensor([0.0, 1.0, 5.0, 2.0, 2.1])}

    def final(query, texts):
        assert texts == ["a", "c"]
        return {"score": torch.tensor([1.0, 2.0])}

    score = cascade_scorer(first, final, 2, retrieval_weight=1.0)
    result = score("q", list("abcde"))["score"]

    assert result.argsort(descending=True).tolist() == [2, 0, 1, 3, 4]
