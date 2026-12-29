"""Read ranked and scored benchmark artifacts against a frozen panel."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from barnardia.rerank.boundary import Boundary
from barnardia.rerank.retrieval import shortlist_order, validate_weight
from barnardia.train.features.panels import unique_fields

from .external_schema import finite_number, validate_external_report


@dataclass(frozen=True)
class Ranking:
    """One question's observed ranking and reporting metadata."""

    positions: list[int]
    seconds: float | None
    complete: bool
    shortlist: list[int] | None
    scored_pairs: int | None = None
    first_input: dict | None = None
    failure_reason: str | None = None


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
    report, report_sha = read_matching(path, panel, fingerprint)
    external = report.get("kind") == "external"
    if external:
        validate_external_report(report, panel)

    method = report_method(report["rows"], method, path)
    shortlist = report.get("shortlist")
    weight = report.get("retrieval_weight", 0)
    validate_weight(weight)
    boundary = Boundary.from_report(report)
    if (weight or boundary) and (shortlist is None or report.get("kind") == "endpoint"):
        raise ValueError(f"{path}: retrieval weight requires a local cascade")
    if shortlist is not None and (type(shortlist) is not int or shortlist < 1):
        raise ValueError(f"{path}: invalid shortlist size")
    if first_stage is not None and (shortlist is None or report.get("kind") == "endpoint"):
        raise ValueError(f"{path}: a local cascade with a declared shortlist is required")

    prior_rows, source = first_stage_source(first_stage, report, panel, fingerprint, report_path=path)
    verified = source is not None and source["model_match"] == "snapshot_sha256"
    depth = 10 if report.get("kind") in {"local", "endpoint"} else None

    untimed = external and report["timing_scope"] is None

    rankings = []
    for index, (query, row) in enumerate(zip(panel, report["rows"], strict=True)):
        label = f"{path} question {query['id']!r}"
        prior = prior_rows[index] if prior_rows else None
        prior_label = f"{first_stage} question {query['id']!r}" if first_stage is not None else None
        partial = external and isinstance(row.get("result"), dict) and row["result"].get("complete") is False
        row_depth = k if partial else depth
        rankings.append(
            read_ranking(
                query,
                row,
                k,
                shortlist,
                prior,
                method,
                label,
                row_depth,
                verified,
                weight,
                boundary,
                untimed,
                prior_label=prior_label,
            )
        )

    metadata = {key: value for key, value in report.items() if key not in {"rows", "summary"}}
    metadata.update(report_sha256=report_sha, score_method=method, first_stage=source)
    metadata["shortlist_source"] = "first_stage_report" if verified else "cascade_ranking"
    if not any(r.shortlist is not None for r in rankings):
        metadata["shortlist_source"] = None
    return Artifact(rankings, metadata, usage_totals(report["rows"]))


def identity(value: Any) -> tuple[type, Any]:
    return type(value), value


def read_matching(path: Path, panel: list[dict], fingerprint: str) -> tuple[dict, str]:
    raw = path.read_bytes()
    try:
        report = json.loads(raw, object_pairs_hook=unique_fields)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error

    if not isinstance(report, dict) or not isinstance(report.get("rows"), list):
        raise ValueError(f"{path}: expected a benchmark report with rows")
    for number, row in enumerate(report["rows"], start=1):
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(f"{path}: expected a question ID in row {number}")
    if report.get("panel_sha256") != fingerprint:
        raise ValueError(f"{path}: panel fingerprint mismatch")
    if [identity(row["id"]) for row in report["rows"]] != [identity(row["id"]) for row in panel]:
        raise ValueError(f"{path}: question IDs do not match the panel in order")
    return report, sha256(raw).hexdigest()


def first_stage_source(
    path: Path | None, report: dict, panel: list[dict], fingerprint: str, *, report_path: Path
) -> tuple[list[dict], dict | None]:
    if path is None:
        return [], None

    first, digest = read_matching(path, panel, fingerprint)
    kind = first.get("kind")
    if (
        kind not in (None, "cross")
        or first.get("shortlist") is not None
        or first.get("retrieval_weight", 0) != 0
        or first.get("set_head_sha256") is not None
        or first.get("final_model_id") is not None
        or any(
            "result" in row or not isinstance(row.get("scores"), dict) or set(row["scores"]) != {"score"}
            for row in first["rows"]
        )
    ):
        raise ValueError(f"{path}: first-stage report must contain standalone cross-encoder scores")

    model = report.get("cross_encoder", report.get("model_id"))
    before, after = snapshot_hash(first, path), snapshot_hash(report, report_path)
    same_model = before == after if before and after else first.get("model_id") == model and bool(model)
    if not same_model or first.get("device") != report.get("device") or not first.get("device"):
        raise ValueError(f"{path}: first-stage model or device differs from the cascade in {report_path}")
    return first["rows"], {
        "report_sha256": digest,
        "model_match": "snapshot_sha256" if before and after else "name_and_device",
    }


def snapshot_hash(report: dict, path: Path) -> str | None:
    digest = report.get("model_sha256")
    if digest is None:
        return None
    if not isinstance(digest, str) or re.fullmatch(r"[a-fA-F0-9]{64}", digest) is None:
        raise ValueError(f"{path}: model_sha256 must be a 64-digit hexadecimal fingerprint")
    return digest.lower()


def usage_totals(rows: list[dict]) -> dict[str, int]:
    reports = [row["usage_summary"] for row in rows if "usage_summary" in row]
    if not reports:
        return {}
    if any(not isinstance(record, dict) for record in reports):
        raise ValueError("invalid token usage summary")

    fields = ("known_total_tokens", "unknown_total_attempts", "unknown_send_calls")
    values = [record.get(field) for record in reports for field in fields]
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("invalid token usage summary")
    return {
        **{field: sum(record[field] for record in reports) for field in fields},
        "overflowed": any(record.get("overflowed") for record in reports),
        "queries_with_usage": len(reports),
    }


def report_method(rows: list[dict], method: str | None, path: Path) -> str | None:
    """Resolve one format before inferring a score column from the first row."""
    expected = {"result"} if "result" in rows[0] else {"scores"}
    for index, row in enumerate(rows, start=1):
        if row.keys() & {"result", "scores"} != expected:
            raise ValueError(
                f"{path}: expected one ranking format (result or scores) throughout, row {index}"
            )

    return score_method(rows[0], method, str(path))


def score_method(row: dict, method: str | None, label: str) -> str | None:
    if "result" in row:
        if method is not None:
            raise ValueError(f"{label}: ranked artifacts do not have score fields")
        return None
    scores = row["scores"]
    if not isinstance(scores, dict) or not scores:
        raise ValueError(f"{label}: expected named score fields")
    # A legacy report can use the empty string as its column name.
    name = next(iter(scores)) if method is None and len(scores) == 1 else method
    if name not in scores:
        raise ValueError(f"{label}: choose a score field from {', '.join(scores)}")

    return name


def _score_values(row: dict, candidate_ids: list, method: str | None, label: str) -> list[float]:
    ids = row.get("ids")
    if not isinstance(ids, list) or list(map(identity, ids)) != list(map(identity, candidate_ids)):
        raise ValueError(f"{label}: scored candidate IDs do not match the panel in order")

    values = row["scores"][score_method(row, method, label)]
    if (
        not isinstance(values, list)
        or len(values) != len(candidate_ids)
        or not all(map(finite_number, values))
    ):
        raise ValueError(f"{label}: expected a finite score for each candidate")

    return values


def scored_positions(
    row: dict,
    candidate_ids: list,
    method: str | None,
    label: str,
    weight: float = 0,
    boundary: Boundary | None = None,
    cutoff: int = 0,
) -> list[int]:
    values = _score_values(row, candidate_ids, method, label)
    if boundary is not None:
        return boundary.order(values, cutoff, weight)
    if weight:
        return shortlist_order(values, weight)
    return sorted(range(len(values)), key=lambda i: (-values[i], i))


def observed_positions(row: dict, ids: list, k: int, label: str, depth: int | None) -> tuple[list[int], bool]:
    result = row["result"]
    complete = result["complete"]
    ranks = result["ids"]
    if not isinstance(ranks, list):
        raise ValueError(f"{label}: ranked candidate IDs must be an array")
    ranks = list(map(identity, ranks))
    positions = {identity(doc_id): index for index, doc_id in enumerate(ids)}
    if type(complete) is not bool or len(set(ranks)) != len(ranks) or any(r not in positions for r in ranks):
        raise ValueError(f"{label}: invalid ranked candidate IDs or completion flag")
    available = len(ranks)
    if depth is not None:
        available = min(depth, available) if complete else depth
    if available < min(k, len(ids)):
        raise ValueError(f"{label}: result does not support the requested cutoff")

    return [positions[r] for r in ranks], complete


def read_shortlist(
    ranking: list[int],
    ids: list,
    shortlist: int | None,
    prior: dict | None,
    complete: bool,
    label: str,
    verified: bool,
    weight: float = 0,
    boundary: Boundary | None = None,
    *,
    prior_label: str | None = None,
) -> list[int] | None:
    if shortlist is None:
        return None

    if not complete:
        # A fallback ranking need not come from the shortlist. Still validate the supplied report.
        if prior is not None:
            _score_values(prior, ids, "score", prior_label or label)
        return None

    size = min(shortlist, len(ids))
    observed = ranking[:size] if len(ranking) >= size else None
    if prior is None:
        return observed

    selected = scored_positions(
        prior,
        ids,
        "score",
        prior_label or label,
        weight if size < len(ids) else 0,
        boundary if size < len(ids) else None,
        size,
    )[:size]
    if not set(ranking[:size]) <= set(selected):
        raise ValueError(f"{label}: ranking disagrees with the supplied first stage")
    return selected if verified else observed


def read_ranking(
    query: dict,
    row: dict,
    k: int,
    shortlist: int | None,
    prior: dict | None,
    method: str | None,
    label: str,
    depth: int | None,
    verified: bool,
    weight: float = 0,
    boundary: Boundary | None = None,
    untimed: bool = False,
    *,
    prior_label: str | None = None,
) -> Ranking:
    ids = [d["id"] for d in query["candidates"]]
    if "result" in row:
        if method is not None:
            raise ValueError(f"{label}: ranked artifacts do not have score fields")
        ranking, complete = observed_positions(row, ids, k, label, depth)
    else:
        ranking, complete = scored_positions(row, ids, method, label), True

    seconds = row["seconds"]
    if untimed:
        if seconds is not None:
            raise ValueError(f"{label}: unexpected latency in an untimed report")
    elif not finite_number(seconds) or seconds < 0:
        raise ValueError(f"{label}: invalid query latency")

    selected = read_shortlist(
        ranking, ids, shortlist, prior, complete, label, verified, weight, boundary, prior_label=prior_label
    )
    pairs = row.get("scored_pairs")
    if pairs is not None and (type(pairs) is not int or pairs < 0):
        raise ValueError(f"{label}: invalid scored-pair count")
    reason = row["result"].get("reason") if not complete else None
    failure = reason if isinstance(reason, str) and reason.strip() else None
    return Ranking(ranking, seconds, complete, selected, pairs, row.get("first_input"), failure)
