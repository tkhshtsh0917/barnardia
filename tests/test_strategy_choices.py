"""Exercise cost limits and competing models independently of learned weights."""

import pytest
import torch

from barnardia.rerank.strategies import Strategy, StrategyRouter

DOCS = ["1", "2", "3", "4"]


def score(query, docs):
    return {"score": torch.tensor([float(d) for d in docs], dtype=torch.float32)}


def option(name, width, gain):
    return Strategy(name, score, width, lambda x: gain)


@pytest.mark.parametrize(
    ("limit", "expected"), [(0, [None, None]), (2, ["small", "small"]), (3, ["small", "large"])]
)
def test_budget_and_per_request_cap(limit, expected):
    options = [option("large", 3, 2.0), option("small", 1, 1.0)]
    router = StrategyRouter(score, options, allowance=2, max_pairs=limit)
    assert [router.rank("q", DOCS).strategy for _ in range(2)] == expected


def test_only_selected_scorer_runs_and_prior_is_reused():
    calls = []

    def record(q, docs):
        calls.append(docs)
        return score(q, docs)

    options = [
        Strategy("wide", record, 3, lambda x: 1.0),
        Strategy("cheap", record, 2, lambda x: 1.0, first_weight=0.25),
    ]
    result = StrategyRouter(record, options, allowance=3, max_pairs=3).rank("q", DOCS)
    assert calls == [DOCS, ["3", "4"]]
    assert (result.strategy, result.pairs, result.credit) == ("cheap", 2, 1)


def test_invalid_option_cannot_fund_next_request():
    values = iter([float("nan"), 0.0])
    options = [option("a", 2, 1.0), Strategy("b", score, 1, lambda x: next(values))]
    router = StrategyRouter(score, options, allowance=1, max_pairs=2)
    with pytest.raises(ValueError, match="finite"):
        router.rank("q", DOCS)
    assert router.rank("q", DOCS).credit == 1


def test_ambiguous_strategies_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        StrategyRouter(score, [option("x", 1, 1.0), option("x", 2, 2.0)], allowance=1, max_pairs=1)


def test_full_width_retains_raw_final_scores():
    def tied(query, docs):
        return {"score": torch.full((len(docs),), 0.1)}

    strategy = Strategy("all", tied, 4, lambda prior: 1.0)
    router = StrategyRouter(score, [strategy], allowance=4, max_pairs=4)
    assert torch.equal(router.rank("q", DOCS).scores, torch.full((4,), 0.1))


def test_low_precision_defaults_preserve_distinct_ordinal_scores():
    docs = list(map(str, range(259)))
    router = StrategyRouter(score, [option("top", 2, 1.0)], allowance=2, max_pairs=2)
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        result = router.rank("q", docs)
    finally:
        torch.set_default_dtype(default)

    assert result.scores.argsort(descending=True, stable=True)[:2].tolist() == [258, 257]
