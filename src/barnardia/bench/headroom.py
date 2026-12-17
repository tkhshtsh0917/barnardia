"""Bound the number of top results that could improve by reordering returned documents."""

from .artifacts import Artifact, Ranking


def _window(documents: list[dict], ranking: Ranking, cutoff: int) -> dict:
    gains = [documents[i]["gain"] for i in ranking.positions[:cutoff]]
    first = gains.index(1) + 1 if 1 in gains else None
    before = gains if first is None else gains[: first - 1]

    return {
        "returned": len(gains),
        "known_positives": gains.count(1),
        "first_known_positive_rank": first,
        "unjudged_before_first_known_positive": before.count(None),
        "unjudged": gains.count(None),
        "positive_below_first": 1 in gains[1:],
        "can_improve_lower": bool(gains and gains[0] == 0 and 1 in gains[1:]),
        "can_improve_upper": bool(gains and gains[0] != 1 and any(g != 0 for g in gains[1:])),
    }


def _summary(windows: list[dict], cutoff: int) -> dict:
    return {
        "queries": len(windows),
        "empty": sum(w["returned"] == 0 for w in windows),
        "below_cutoff": sum(w["returned"] < cutoff for w in windows),
        "with_unjudged": sum(w["unjudged"] > 0 for w in windows),
        "positive_below_first": sum(w["positive_below_first"] for w in windows),
        "can_improve_lower": sum(w["can_improve_lower"] for w in windows),
        "can_improve_upper": sum(w["can_improve_upper"] for w in windows),
    }


def add_headroom(report: dict, panel: list[dict], baseline: Artifact, candidate: Artifact) -> None:
    """Report separate bounds for each ranking using only its observed prefix."""
    cutoff = report["cutoff"]
    report["headroom"] = {}
    for name, artifact in (("baseline", baseline), ("candidate", candidate)):
        windows = []
        for row, query, ranking in zip(report["rows"], panel, artifact.rankings, strict=True):
            detail = _window(query["candidates"], ranking, cutoff)
            row.setdefault("headroom", {})[name] = detail
            windows.append(detail)

        report["headroom"][name] = _summary(windows, cutoff)
