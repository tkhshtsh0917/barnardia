"""Keep question and citation identities stable across shortlist selection."""

import pytest

from barnardia.evidence.support import plan_single_reads


def test_reader_sees_only_selected_documents_in_presentation_order():
    support = [[1, 0.5, 0.5], [1, 0.8, 0], [1, 0, 0.4]]

    assert plan_single_reads(support, [2, 1], threshold=0.5) == (2, 1, None)


def test_zero_threshold_and_empty_shortlist():
    support = [[0], [0]]

    assert plan_single_reads(support, [0], threshold=0) == (0, 0)
    assert plan_single_reads(support, [], threshold=0) == (None, None)


@pytest.mark.parametrize("indices", [[-1], [1], [False], [0, 0]])
def test_invalid_shortlists(indices):
    with pytest.raises(ValueError, match="passage"):
        plan_single_reads([[1]], indices, threshold=0.5)


@pytest.mark.parametrize("support", [[], [[1], []], [[0, float("nan")]]])
def test_invalid_support_even_outside_the_shortlist(support):
    with pytest.raises(ValueError, match="question|support"):
        plan_single_reads(support, [], threshold=0.5)


def test_invalid_threshold():
    with pytest.raises(ValueError, match="threshold"):
        plan_single_reads([[1]], [0], threshold=True)
