import pytest

from barnardia.bench.schedule_search import Policy, evaluate, search


def test_bounded_search_replays_and_does_not_repeat_candidates():
    rows = [dict(ids=list(range(100)), scores=list(reversed(range(100))), gold=0)]
    pool = [Policy(20, q, layout) for q in range(2, 5) for layout in ("dealt", "contiguous")]
    first = search(rows, pool, 5, 42, True)

    assert first == search(rows, pool, 5, 42, True)
    assert len({item[1] for item in first[1]}) == 5
    assert evaluate(first[0][1], rows)["ndcg10"] == 1.0
    with pytest.raises(ValueError, match="budget exceeds"):
        search(rows, pool, 7, 42, True)
