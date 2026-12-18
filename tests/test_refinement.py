"""The scorer must keep a common output scale across both decisions."""

import pytest
import torch

from barnardia.rerank.refinement import refine_scorer


def primary(query, texts):
    return {"score": torch.tensor([float(t) for t in texts])}


def test_boundary_and_stable_tail():
    calls = []

    def second(query, texts):
        calls.append((query, texts))
        return {"score": torch.tensor([1.0, 2.0, 2.0])}

    run = refine_scorer(primary, second, width=3, max_gap=1, weight=1)
    assert run("q", ["0", "5", "4", "2", "1"])["score"].tolist() == [1, 3, 5, 4, 2]
    assert run("q", ["0", "2"])["score"].tolist() == [1, 2]
    assert run("q", ["8"])["score"].tolist() == [1]
    assert calls == [("q", ["5", "4", "2"])]


def test_fuse_on_prefix_and_break_ties_by_original_rank():
    def reverse(query, texts):
        return {"score": -1000 * primary(query, texts)["score"]}

    run = refine_scorer(primary, reverse, width=3, max_gap=2, weight=0.5)
    assert run("q", ["1", "2"])["score"].tolist() == [1, 2]
    assert run("q", ["2", "2"])["score"].tolist() == [2, 1]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("weight", True),
        ("weight", 0),
        ("weight", 1.5),
        ("width", 1),
        ("max_gap", float("nan")),
        ("max_gap", -1),
    ],
)
def test_invalid_parameters(field, value):
    options = dict(width=2, max_gap=1, weight=0.5)
    options[field] = value
    with pytest.raises(ValueError, match="expected"):
        refine_scorer(primary, primary, **options)


@pytest.mark.parametrize("bad", [[1.0], [float("inf"), 1.0], [1, 2]])
def test_reject_misaligned_secondary_scores(bad):
    def second(query, texts):
        return {"score": torch.tensor(bad)}

    run = refine_scorer(primary, second, width=3, max_gap=1, weight=0.1)
    with pytest.raises(ValueError, match="per candidate"):
        run("q", ["1", "2"])
