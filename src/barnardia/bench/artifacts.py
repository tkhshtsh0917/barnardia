"""Read ranked and scored benchmark artifacts against a frozen panel."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Ranking:
    """One question's observed ranking and reporting metadata."""

    positions: list[int]
    seconds: float
    complete: bool
    shortlist: list[int] | None
    scored_pairs: int | None = None


@dataclass(frozen=True)
class Artifact:
    """Validated per-query rankings in panel order."""

    rankings: list[Ranking]
    metadata: dict[str, Any]
    usage: dict[str, int]


def cross_pairs(candidates: int, shortlist: int | None) -> int:
    """Count pair evaluations, accounting for the direct path on small pools."""
    return candidates + shortlist if shortlist is not None and candidates > shortlist else candidates


def read_artifact(
    path: Path,
    panel: list[dict],
    fingerprint: str,
    k: int,
    method: str | None = None,
    first_stage: Path | None = None,
) -> Artifact:
    """Accept full-score artifacts and scheduled top-k artifacts from earlier releases."""
    report = read_matching(path, panel, fingerprint)
    shortlist = report.get("shortlist")
    if shortlist is not None and (type(shortlist) is not int or shortlist < 1):
        raise ValueError(f"{path}: invalid shortlist size")
    if first_stage is not None and (shortlist is None or report.get("kind") == "endpoint"):
        raise ValueError(f"{path}: a local cascade with a declared shortlist is required")

    preliminary = read_matching(first_stage, panel, fingerprint) if first_stage else None
    if preliminary is not None:
        verify_first_stage(report, preliminary)

    rankings = []
    for index, (query, row) in enumerate(zip(panel, report["rows"], strict=True)):
        label = f"{path} question {query['id']!r}"
        prior = preliminary["rows"][index] if preliminary else None
        rankings.append(read_ranking(query, row, k, shortlist, prior, method, label))

    metadata = {key: value for key, value in report.items() if key not in {"rows", "summary"}}
    metadata["shortlist_source"] = "first_stage_report" if preliminary else "full_cascade_ranking"
    if not any(r.shortlist is not None for r in rankings):
        metadata["shortlist_source"] = None
    return Artifact(rankings, metadata, usage_totals(report["rows"]))


def read_matching(path: Path, panel: list[dict], fingerprint: str) -> dict:
    report = json.loads(path.read_text())
    if not isinstance(report, dict) or not isinstance(report.get("rows"), list):
        raise ValueError(f"{path}: expected a benchmark report with rows")
    if report["panel_sha256"] != fingerprint:
        raise ValueError(f"{path}: panel fingerprint mismatch")
    if [row["id"] for row in report["rows"]] != [row["id"] for row in panel]:
        raise ValueError(f"{path}: question IDs do not match the panel in order")
    return report


def verify_first_stage(report: dict, first: dict) -> None:
    if first.get("shortlist") is not None or first.get("final_model_id") is not None:
        raise ValueError("first-stage report must contain independent scores")
    model = report.get("cross_encoder", report.get("model_id"))
    before, after = first.get("model_sha256"), report.get("model_sha256")
    same_model = before == after if before and after else first.get("model_id") == model and bool(model)
    if not same_model or first.get("device") != report.get("device") or not first.get("device"):
        raise ValueError("first-stage model or device differs from the cascade")


def usage_totals(rows: list[dict]) -> dict[str, int]:
    reports = [row["usage_summary"] for row in rows if "usage_summary" in row]
    if not reports:
        return {}

    fields = ("known_total_tokens", "unknown_total_attempts", "unknown_send_calls")
    values = [record.get(field) for record in reports for field in fields]
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("invalid token usage summary")
    return {
        **{field: sum(record[field] for record in reports) for field in fields},
        "overflowed": any(record.get("overflowed") for record in reports),
        "queries_with_usage": len(reports),
    }


def scored_positions(row: dict, candidate_ids: list, method: str | None, label: str) -> list[int]:
    if row["ids"] != candidate_ids:
        raise ValueError(f"{label}: scored candidate IDs do not match the panel in order")

    scores = row["scores"]
    if not isinstance(scores, dict) or not scores:
        raise ValueError(f"{label}: expected named score fields")
    name = method or (next(iter(scores)) if len(scores) == 1 else None)
    if name not in scores:
        raise ValueError(f"{label}: choose a score field from {', '.join(scores)}")

    values = scores[name]
    if len(values) != len(candidate_ids) or not all(
        type(v) in (int, float) and math.isfinite(v) for v in values
    ):
        raise ValueError(f"{label}: expected a finite score for each candidate")

    return sorted(range(len(values)), key=lambda i: (-values[i], i))


def observed_positions(row: dict, ids: list, k: int, label: str) -> tuple[list[int], bool]:
    result = row["result"]
    complete = result["complete"]
    ranks = result["ids"]
    if not isinstance(ranks, list):
        raise ValueError(f"{label}: ranked candidate IDs must be an array")
    positions = {doc_id: index for index, doc_id in enumerate(ids)}
    if type(complete) is not bool or len(set(ranks)) != len(ranks) or any(r not in positions for r in ranks):
        raise ValueError(f"{label}: invalid ranked candidate IDs or completion flag")
    if complete and len(ranks) < min(k, len(ids)):
        raise ValueError(f"{label}: complete result does not contain the requested cutoff")

    return [positions[r] for r in ranks], complete


def read_shortlist(
    ranking: list[int], ids: list, shortlist: int | None, prior: dict | None, complete: bool, label: str
) -> list[int] | None:
    if shortlist is None or not complete:
        return None

    size = min(shortlist, len(ids))
    if prior is None:
        return ranking[:size] if len(ranking) == len(ids) else None

    selected = scored_positions(prior, ids, "score", label)[:size]
    if not set(ranking[:size]) <= set(selected):
        raise ValueError(f"{label}: ranking disagrees with the supplied first stage")
    return selected


def read_ranking(
    query: dict, row: dict, k: int, shortlist: int | None, prior: dict | None, method: str | None, label: str
) -> Ranking:
    ids = [d["id"] for d in query["candidates"]]
    if "result" in row:
        if method is not None:
            raise ValueError(f"{label}: ranked artifacts do not have score fields")
        ranking, complete = observed_positions(row, ids, k, label)
    else:
        ranking, complete = scored_positions(row, ids, method, label), True

    seconds = row["seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{label}: invalid query latency")

    selected = read_shortlist(ranking, ids, shortlist, prior, complete, label)
    pairs = row.get("scored_pairs")
    if pairs is not None and (type(pairs) is not int or pairs < 0):
        raise ValueError(f"{label}: invalid scored-pair count")
    return Ranking(ranking, seconds, complete, selected, pairs)
