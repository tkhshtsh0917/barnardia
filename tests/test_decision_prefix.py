"""Check bounded prefix selection and explicit abstention."""

import pytest

from barnardia.decision import PrefixDecision, select_prefix


def test_first_passing_prefix():
    observed = []

    def judge(items):
        observed.append(items)
        return len(items) / 4

    result = select_prefix("abcd", [1, 3, 4], judge, threshold=0.75)

    assert result == PrefixDecision(3, True, ((1, 0.25), (3, 0.75)))
    assert observed == [("a",), ("a", "b", "c")]


def test_abstain_at_budget():
    result = select_prefix("abcd", [1, 2], lambda _: 0, threshold=0.1)

    assert result == PrefixDecision(2, False, ((1, 0.0), (2, 0.0)))


@pytest.mark.parametrize("sizes", [[], [1, 1], [0], [1, 3], [True], [2, 1]])
def test_validate_every_length_before_call(sizes):
    with pytest.raises(ValueError, match="prefix lengths"):
        select_prefix("ab", sizes, lambda _: pytest.fail("unexpected call"), threshold=0)


@pytest.mark.parametrize("bad", [-1, True, float("nan"), 1.1])
def test_invalid_decisions(bad):
    with pytest.raises(ValueError, match="probability"):
        select_prefix("a", [1], lambda _: bad, threshold=0.5)

    with pytest.raises(ValueError, match="threshold"):
        select_prefix("a", [1], lambda _: 0, threshold=bad)
