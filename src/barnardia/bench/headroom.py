"""Bound the number of top results that could improve by reordering returned documents."""

from .artifacts import Artifact, Ranking


def _decision(gains: list[int | None]) -> tuple[str, int | None]:
    """Classify the opportunity and suggest one rank to judge if it remains open."""
    if not gains:
        return "empty", None
    if gains[0] == 1:
        return "first_positive", None
    if all(gain == 0 for gain in gains[1:]):
        return "no_alternative", None

    if gains[0] is None:
        return "unresolved", 1
    if 1 in gains[1:]:
        return "can_promote", None

    return "unresolved", gains.index(None) + 1


def _window(documents: list[dict], ranking: Ranking, cutoff: int) -> dict:
    gains = [documents[i]["gain"] for i in ranking.positions[:cutoff]]
    status, rank = _decision(gains)
    first = gains.index(1) + 1 if 1 in gains else None
    before = gains if first is None else gains[: first - 1]

    return {
        "status": status,
        "next_judgment_rank": rank,
        "returned": len(gains),
        "known_positives": gains.count(1),
        "first_known_positive_rank": first,
        "unjudged_before_first_known_positive": before.count(None),
        "unjudged": gains.count(None),
        "positive_below_first": 1 in gains[1:],
        "can_improve_lower": status == "can_promote",
        "can_improve_upper": status in ("can_promote", "unresolved"),
    }


def _summary(windows: list[dict], cutoff: int) -> dict:
    return {
        "queries": len(windows),
        "unresolved": sum(w["status"] == "unresolved" for w in windows),
        "empty": sum(w["returned"] == 0 for w in windows),
        "below_cutoff": sum(w["returned"] < cutoff for w in windows),
        "with_unjudged": sum(w["unjudged"] > 0 for w in windows),
        "positive_below_first": sum(w["positive_below_first"] for w in windows),
        "can_improve_lower": sum(w["can_improve_lower"] for w in windows),
        "can_improve_upper": sum(w["can_improve_upper"] for w in windows),
    }


def add_headroom(
    report: dict, panel: list[dict], baseline: Artifact, candidate: Artifact, *, include_ids: bool = False
) -> None:
    """Report separate bounds for each ranking using only its observed prefix."""
    cutoff = report["cutoff"]
    report["headroom"] = {}
    for name, artifact in (("baseline", baseline), ("candidate", candidate)):
        windows = []
        for row, query, ranking in zip(report["rows"], panel, artifact.rankings, strict=True):
            detail = _window(query["candidates"], ranking, cutoff)
            if include_ids:
                rank = detail["next_judgment_rank"]
                detail["next_judgment_id"] = (
                    query["candidates"][ranking.positions[rank - 1]]["id"] if rank is not None else None
                )
            row.setdefault("headroom", {})[name] = detail
            windows.append(detail)

        report["headroom"][name] = _summary(windows, cutoff)
