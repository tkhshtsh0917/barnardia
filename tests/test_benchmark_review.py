"""Check paired review independently of the artifact format."""

import pytest

from barnardia.bench.artifacts import Artifact, Ranking
from barnardia.bench.review import pairs, review_delta


def artifact(*indices):
    return Artifact([Ranking([] if i is None else [i], 0, True, None) for i in indices], {}, {})


def changes(records=None):
    panel = [dict(id=i, query="q", candidates=[dict(text=s) for s in ("x", "x", "y")]) for i in range(3)]
    return pairs(panel, artifact(0, 0, 0), artifact(0, 1, 2), records=records)


@pytest.mark.parametrize("seed", [1, 2])
def test_count_all_questions(seed):
    (pair,) = changes()
    record = dict(key=pair.key, labels=["Y" if s == "x" else "P" for s in pair.texts])
    result = review_delta([pair], [record], 3, 100, seed)
    assert result["delta"] == -1 / 3
    assert result["unknown_bounds"] == [-1 / 3, -1 / 3]
    assert result["interval_95"][1] == 0


def test_no_changes():
    assert review_delta([], [], 3, 100, 17)["interval_95"] == [0, 0]


@pytest.mark.parametrize("error", ["missing", "extra", "duplicate", "invalid"])
def test_require_one_label_pair(error):
    items = changes()
    record = dict(key=items[0].key, labels=["U", "N"])
    records = {
        "missing": [],
        "extra": [record, dict(record, key="other")],
        "duplicate": [record, record],
        "invalid": [dict(record, labels=["Y", 1])],
    }
    with pytest.raises(ValueError, match="review"):
        review_delta(items, records[error], 3, 100, 17)


def test_missing_first():
    with pytest.raises(ValueError, match="first result"):
        pairs([{}], artifact(None), artifact(0))


def test_review_order_is_independent_of_bootstrap_seed(monkeypatch):
    from barnardia.bench import review

    # Exercise both orders deterministically without relying on a lucky shuffle.
    for side in (0, 1):
        monkeypatch.setattr(review.SystemRandom, "getrandbits", lambda self, n, value=side: value)
        (pair,) = changes()
        assert pair.swapped == bool(side)
        row = dict(key=pair.key, labels=["N", "Y"])
        monkeypatch.setattr(review.SystemRandom, "getrandbits", lambda self, n, value=side: 1 - value)
        assert changes([row]) == [pair]
        reverse = changes()[0]
        with pytest.raises(ValueError, match="one displayed order"):
            changes([row, dict(row, key=reverse.key)])
        with pytest.raises(ValueError, match="one displayed order"):
            changes([])
