"""Check preselection from several retrieval systems."""

import pytest

from barnardia.rerank.fusion import fuse_rankings


def test_shared_candidates_are_selected_once_before_cutoff():
    rankings = [["a", "b"], ["c", "b"]]

    assert fuse_rankings(rankings, limit=2) == ["b", "a"]
    assert fuse_rankings(rankings, limit=2, weights=[1, 2]) == ["b", "c"]
    assert fuse_rankings(rankings, limit=2, k=0) == ["a", "b"]
    assert fuse_rankings([[], ["z", "a"]], limit=5) == ["z", "a"]


@pytest.mark.parametrize("rankings", [[], ["ab"], [["a", "a"]], [[" "]], [[1]]])
def test_invalid_rankings(rankings):
    with pytest.raises(ValueError, match="expected"):
        fuse_rankings(rankings, limit=1)


@pytest.mark.parametrize("weights", [[], [0], [-1], [True], [float("inf")], [float("nan")]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError, match="weight"):
        fuse_rankings([["a"]], limit=1, weights=weights)


def test_overflowing_combination():
    with pytest.raises(ValueError, match="overflow"):
        fuse_rankings([["a"], ["a"]], limit=1, weights=[1e308, 1e308], k=0)


@pytest.mark.parametrize(("limit", "k"), [(0, 60), (1, -1), (True, 60), (1, 1.5)])
def test_invalid_cutoffs(limit, k):
    with pytest.raises(ValueError, match="positive limit"):
        fuse_rankings([["a"]], limit=limit, k=k)


def test_three_way_tie_preserves_first_appearance_across_permutations():
    filler = ["x", "y", "z", "w", "v"]
    lists = [["a", *filler, "b"], ["c", "b", *filler[:4], "a"], ["b", "a"]]

    result = fuse_rankings(lists, limit=10)

    assert result.index("a") < result.index("b")
