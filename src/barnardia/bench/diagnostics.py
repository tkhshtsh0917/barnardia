"""Locate first-result changes and missing judgments without copying document text."""

from .artifacts import Artifact, Ranking


def _first(documents: list[dict], ranking: Ranking) -> dict | None:
    if not ranking.positions:
        return None

    document = documents[ranking.positions[0]]
    return {"id": document["id"], "gain": document["gain"]}


def _outcome(before: dict | None, after: dict | None) -> str:
    if before is None or after is None:
        return "missing"
    if before["gain"] is None or after["gain"] is None:
        return "unjudged"
    if before["gain"] == after["gain"]:
        return "tie"

    return "win" if after["gain"] > before["gain"] else "loss"


def _question(documents: list[dict], before: Ranking, after: Ranking, row: dict, cutoff: int) -> dict:
    first = _first(documents, before)
    second = _first(documents, after)
    positions = dict.fromkeys(before.positions[:cutoff] + after.positions[:cutoff])
    unjudged = [documents[i]["id"] for i in positions if documents[i]["gain"] is None]

    baseline = row["baseline"]["ndcg"]
    candidate = row["candidate"]["ndcg"]
    return {
        "baseline_first": first,
        "candidate_first": second,
        "first_changed": before.positions[:1] != after.positions[:1],
        "first_outcome": _outcome(first, second),
        "unjudged_ids": unjudged,
        "ndcg_delta": None if baseline is None or candidate is None else candidate - baseline,
    }


def add_diagnostics(report: dict, panel: list[dict], baseline: Artifact, candidate: Artifact) -> None:
    """Attach per-question details and count outcomes including incomplete responses."""
    counts = dict.fromkeys(("win", "tie", "loss", "missing", "unjudged"), 0)
    changed = unjudged = 0

    for row, query, before, after in zip(
        report["rows"], panel, baseline.rankings, candidate.rankings, strict=True
    ):
        detail = _question(query["candidates"], before, after, row, report["cutoff"])
        row["diagnostics"] = detail
        counts[detail["first_outcome"]] += 1
        changed += detail["first_changed"]
        unjudged += bool(detail["unjudged_ids"])

    report["diagnostics"] = {
        "first_outcomes": counts,
        "first_changed_queries": changed,
        "queries_with_unjudged_results": unjudged,
    }
