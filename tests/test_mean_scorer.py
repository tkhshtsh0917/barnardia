"""Exercise panel alignment and failure handling in a local ensemble."""

import pytest
import torch

from barnardia.rerank.ensemble import mean_scorer
from barnardia.rerank.scorers import cascade_scorer


def test_finalists_retain_input_order_and_tail() -> None:
    calls = []

    def first(query: str, texts: list[str]) -> dict[str, torch.Tensor]:
        return {"score": torch.tensor([1.0, 3.0, 0.0, 4.0])}

    def final(query: str, texts: list[str]) -> dict[str, torch.Tensor]:
        calls.append((query, texts.copy()))
        texts.clear()
        return {"score": torch.tensor([3.0, 3.0])}

    scorer = cascade_scorer(first, mean_scorer(final, final), 2)
    result = scorer("q", ["a", "b", "c", "d"])

    assert calls == [("q", ["b", "d"])] * 2
    assert result["score"].tolist() == [2, 4, 1, 3]


def test_accumulation_does_not_overflow_half_precision() -> None:
    def large(query: str, texts: list[str]) -> dict[str, torch.Tensor]:
        return {"score": torch.tensor([60000.0, 4.0], dtype=torch.float16)}

    def small(query: str, texts: list[str]) -> dict[str, torch.Tensor]:
        return {"score": torch.tensor([60000.0, -2.0])}

    assert mean_scorer(large, small)("q", ["a", "b"])["score"].tolist() == [60000, 1]


@pytest.mark.parametrize(
    "bad", [None, torch.ones(2, 1), torch.tensor([1, 2]), torch.tensor([float("nan"), 1])]
)
def test_invalid_member_output_is_not_broadcast(bad: torch.Tensor | None) -> None:
    with pytest.raises(ValueError, match="per candidate"):
        mean_scorer(lambda q, texts: {"score": bad})("q", ["a", "b"])


def test_empty_ensemble_is_invalid() -> None:
    with pytest.raises(ValueError, match="callable"):
        mean_scorer()
