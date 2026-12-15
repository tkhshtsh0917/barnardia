"""Check routing decisions against the existing fixed cascade."""

import pytest
import torch

from barnardia.rerank.routing import GainModel, RoutedCascade
from barnardia.rerank.scorers import cascade_scorer


def first(query, texts):
    return {"score": torch.tensor([float(t) for t in texts])}


def final(query, texts):
    return {"score": -first(query, texts)["score"]}


def test_prefix_and_reuse():
    calls = []

    def record(q, docs):
        calls.append(len(docs))
        return first(q, docs)

    router = RoutedCascade(record, final, lambda x: 0.5, allowance=2, shortlist=3, threshold=0.5)
    docs = ["4", "1", "2", "3"]
    fixed = cascade_scorer(first, final, 3)
    results = [router.rank("q", docs) for _ in range(3)]

    assert calls == [4, 4, 4]
    assert [(r.pairs, r.credit) for r in results] == [(0, 2), (3, 1), (3, 0)]
    assert torch.equal(results[0].scores, first("q", docs)["score"])
    assert torch.equal(results[1].scores, fixed("q", docs)["score"])


def test_invalid_predictions_do_not_fund_future_queries():
    predictions = iter([float("nan"), 1.0, 0.0, -1.0, 0.4, 1.0])
    router = RoutedCascade(first, final, lambda x: next(predictions), allowance=1, shortlist=2, threshold=0.5)
    with pytest.raises(ValueError, match="predicted gain"):
        router.rank("q", ["1", "2"])

    assert [router.rank("q", ["1", "2"]).pairs for _ in range(5)] == [0, 0, 0, 0, 2]


def test_failure_consumes_reservation():
    router = RoutedCascade(
        first, lambda q, d: {"score": torch.ones(1)}, lambda x: 1.0, allowance=1, shortlist=2
    )
    docs = ["1", "2", "3"]
    assert router.rank("q", docs).credit == 1
    with pytest.raises(ValueError, match="final score"):
        router.rank("q", docs)
    assert router.rank("q", docs).credit == 1


@pytest.mark.parametrize("quadratic", [False, True])
def test_gain_fit(quadratic):
    scores = torch.stack([torch.arange(100.0) * i for i in range(6)])
    model = GainModel.fit(scores, torch.arange(6.0) - 2.5, quadratic=quadratic)
    assert model(scores[0]) < 0 < model(scores[-1])
    assert model(scores[-1].flip(0)) == pytest.approx(model(scores[-1]))
    with pytest.raises(ValueError, match="width"):
        model(torch.zeros(99))
    with pytest.raises(ValueError, match="gain"):
        GainModel.fit(scores, torch.full((6,), torch.nan))
