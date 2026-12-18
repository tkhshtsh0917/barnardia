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


@pytest.mark.parametrize(("weight", "winner"), [(0.5, 0), (0.5000000000000001, 1), (0.49999999999999994, 0)])
@pytest.mark.parametrize("texts", [["1", "0"], ["1", "0", "-1"]])
def test_two_opposing_scores_cancel_only_at_equal_weight(texts, weight, winner):
    def second(query, documents):
        assert documents == ["1", "0"]
        return {"score": torch.tensor([-10.0, -3.0])}

    run = refine_scorer(primary, second, width=2, max_gap=1, weight=weight)
    scores = run("q", texts)["score"]
    assert scores.argmax().item() == winner
    assert scores.argmin().item() == (2 if len(texts) == 3 else 1 - winner)


@pytest.mark.parametrize("texts", ["ab", {"a": 1}, [None], []])
def test_reject_invalid_panel_before_calling_primary(texts):
    def unused(*args):
        pytest.fail("invalid panel reached scorer")

    run = refine_scorer(unused, unused, width=2, max_gap=1, weight=0.5)
    with pytest.raises(ValueError, match="expected"):
        run("q", texts)


@pytest.mark.parametrize("output", [None, [], torch.ones(2)])
def test_reject_non_mapping_scorer_results(output):
    run = refine_scorer(lambda q, ds: output, primary, width=2, max_gap=1, weight=0.5)
    with pytest.raises(ValueError, match="expected"):
        run("q", ["a", "b"])


@pytest.mark.parametrize(
    ("additional", "weight", "expected"),
    [
        ([-12.0, -11.0, -10.0], 0.5, [3, 2, 1]),
        ([-12.0, -11.0, -10.0], 0.5000000000000001, [1, 2, 3]),
        ([-12.0, -10.0, -11.0], 0.5, [2, 3, 1]),
        ([0.1, 0.1, 0.1], 1, [3, 2, 1]),
        ([0.1, 0.1, 0.1], 0.5, [3, 2, 1]),
    ],
)
def test_rank_a_full_prefix_without_rounding_away_ties_or_differences(additional, weight, expected):
    def second(query, texts):
        return {"score": torch.tensor(additional, dtype=torch.double)}

    run = refine_scorer(primary, second, width=3, max_gap=1, weight=weight)
    assert run("q", ["2", "1", "0"])["score"].tolist() == expected


def test_break_partial_ties_by_primary_rank_not_input_position():
    def second(query, texts):
        assert texts == ["3", "2", "1", "0"]
        return {"score": torch.tensor([-12.0, -11.0, -14.0, -13.0])}

    run = refine_scorer(primary, second, width=4, max_gap=1, weight=0.5)
    assert run("q", ["0", "1", "2", "3"])["score"].tolist() == [1, 2, 3, 4]


def test_gap_threshold_can_exceed_int64():
    run = refine_scorer(primary, primary, width=2, max_gap=2**65, weight=0.5)
    assert run("q", ["1", "3"])["score"].tolist() == [1, 2]
