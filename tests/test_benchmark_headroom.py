"""Check headroom against every binary completion of small partially judged lists."""

from itertools import product

from barnardia.bench.artifacts import Artifact, Ranking
from barnardia.bench.headroom import add_headroom


def opportunities(gains):
    choices = [(0, 1) if value is None else (value,) for value in gains]
    return [bool(row and not row[0] and any(row[1:])) for row in product(*choices)]


def test_bounds_and_aggregates_for_incomplete_results():
    cases = [row for n in range(5) for row in product([0, 1, None], repeat=n)]
    panel = [{"candidates": [{"gain": g} for g in row]} for row in cases]
    ranked = Artifact([Ranking(list(range(len(row))), 0, False, None) for row in cases], {}, {})
    empty = Artifact([Ranking([], 0, False, None) for _ in cases], {}, {})
    report = {"cutoff": 3, "rows": [{} for _ in cases]}

    add_headroom(report, panel, ranked, empty)

    for row, gains in zip(report["rows"], cases, strict=True):
        window = gains[:3]
        bounds = opportunities(window)
        detail = row["headroom"]["baseline"]
        first = next((n for n, g in enumerate(window, 1) if g == 1), None)

        assert detail["can_improve_lower"] is all(bounds)
        assert detail["can_improve_upper"] is any(bounds)
        assert detail["first_known_positive_rank"] == first
        assert detail["unjudged_before_first_known_positive"] == window[:first].count(None)
        assert detail["known_positives"] == window.count(1)
        assert detail["unjudged"] == window.count(None)
        assert detail["positive_below_first"] == (1 in window[1:])
        assert detail["returned"] == len(window)

    summary = report["headroom"]["baseline"]
    assert summary["can_improve_lower"] == sum(all(opportunities(row[:3])) for row in cases)
    assert summary["can_improve_upper"] == sum(any(opportunities(row[:3])) for row in cases)
    assert summary["below_cutoff"] == sum(len(row) < 3 for row in cases)
    assert report["headroom"]["candidate"]["empty"] == len(cases)
    assert report["headroom"]["candidate"]["can_improve_upper"] == 0


def test_next_judgment_resolves_exactly_the_ambiguous_windows():
    cases = [row for n in range(6) for row in product([0, 1, None], repeat=n)]
    panel = [{"candidates": [{"gain": g} for g in row]} for row in cases]
    ranked = Artifact([Ranking(list(reversed(range(len(row)))), 0, False, None) for row in cases], {}, {})
    report = {"cutoff": 4, "rows": [{} for _ in cases]}

    add_headroom(report, panel, ranked, ranked)

    for row, gains in zip(report["rows"], cases, strict=True):
        window = gains[::-1][:4]
        detail = row["headroom"]["candidate"]
        rank = detail["next_judgment_rank"]
        resolved = len(set(opportunities(window))) == 1

        if resolved:
            assert rank is None
            if not window:
                assert detail["status"] == "empty"
            elif window[0] == 1:
                assert detail["status"] == "first_positive"
            elif all(opportunities(window)):
                assert detail["status"] == "can_promote"
            else:
                assert detail["status"] == "no_alternative"
        else:
            assert detail["status"] == "unresolved"
            assert rank == window.index(None) + 1

    summary = report["headroom"]["candidate"]
    assert summary["unresolved"] == summary["can_improve_upper"] - summary["can_improve_lower"]
