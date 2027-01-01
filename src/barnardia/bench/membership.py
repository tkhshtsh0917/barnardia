"""Compare membership independently of the order within each result set."""

from __future__ import annotations

from statistics import fmean

from .artifacts import Artifact


def _changes(documents: list[dict], positions: set[int]) -> dict:
    """Keep panel order for IDs, even when two rankings break ties differently."""
    labels = {1: "positive", 0: "negative", None: "unjudged"}
    counts = dict.fromkeys(labels.values(), 0)
    ids = []
    for i in sorted(positions):
        doc = documents[i]
        counts[labels[doc["gain"]]] += 1
        ids.append(doc["id"])

    return {"ids": ids, **counts}


def membership(documents: list[dict], before: set[int], after: set[int]) -> dict:
    """Report directional changes between sets of validated panel positions."""
    common = len(before & after)
    union = len(before | after)
    return {
        "baseline_size": len(before),
        "candidate_size": len(after),
        "common": common,
        "jaccard": common / union if union else None,
        "removed": _changes(documents, before - after),
        "added": _changes(documents, after - before),
    }


def _summary(rows: list[dict], key: str) -> dict:
    """Count missing pairs separately. Never credit incomplete runs as stable."""
    observed = [r[key] for r in rows if r[key] is not None]
    values = [x["jaccard"] for x in observed if x["jaccard"] is not None]
    result = {
        "queries": len(observed),
        "unavailable": len(rows) - len(observed),
        "jaccard_queries": len(values),
        "mean_jaccard": fmean(values) if values else None,
        "mean_common": fmean(x["common"] for x in observed) if observed else None,
    }
    for direction in ("removed", "added"):
        result[direction] = {
            label: sum(x[direction][label] for x in observed)
            for label in ("positive", "negative", "unjudged")
        }

    return result


def add_membership(report: dict, panel: list[dict], baseline: Artifact, candidate: Artifact) -> None:
    """Attach top-k changes and independently reconstructed shortlist changes."""
    verified = all(x.metadata.get("shortlist_source") == "first_stage_report" for x in (baseline, candidate))
    cutoff = report["cutoff"]
    details = []
    for row, query, left, right in zip(
        report["rows"], panel, baseline.rankings, candidate.rankings, strict=True
    ):
        docs = query["candidates"]
        complete = left.complete and right.complete
        short = min(len(left.positions), len(right.positions)) < min(cutoff, len(docs))
        top = shortlist = None
        if complete and not short:
            top = membership(docs, set(left.positions[:cutoff]), set(right.positions[:cutoff]))
        if verified and complete and left.shortlist is not None and right.shortlist is not None:
            shortlist = membership(docs, set(left.shortlist), set(right.shortlist))

        row["membership"] = {"top_k": top, "shortlist": shortlist, "short_result": short}
        details.append(row["membership"])

    report["membership"] = {
        "incomplete_queries": sum(
            not (a.complete and b.complete)
            for a, b in zip(baseline.rankings, candidate.rankings, strict=True)
        ),
        "short_queries": sum(r["short_result"] for r in details),
        "top_k": _summary(details, "top_k"),
        "shortlist": _summary(details, "shortlist"),
    }
