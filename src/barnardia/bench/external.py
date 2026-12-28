"""Import an external ranker's scores or ordered IDs for an existing text panel."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path

from barnardia.train.features.panels import load_panel

from .compare import _publish


def _identifier(value: object) -> str | int:
    if type(value) not in (str, int):
        raise ValueError("expected a string or integer ID")

    return value


def _index(rows: Iterable[dict]) -> dict:
    indexed = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected a record with an ID")

        key = _identifier(row.get("id"))
        if key in indexed:
            raise ValueError(f"duplicate ID {key!r}")
        indexed[key] = row

    return indexed


def _number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _scores(ids: list, scores: list) -> dict:
    by_id = _index(scores)
    if by_id.keys() != set(ids):
        raise ValueError("scores must cover exactly the panel candidates")

    for entry in scores:
        if entry.keys() != {"id", "score"} or not _number(entry["score"]):
            raise ValueError("expected one finite score for each candidate")

    return {"ids": ids, "scores": {"score": [by_id[key]["score"] for key in ids]}}


def _ranking(ids: list, row: dict) -> dict:
    order = row["ids"]
    observed = {_identifier(key) for key in order}
    if len(observed) != len(order) or not observed.issubset(ids):
        raise ValueError("expected unique ranked IDs from this question")

    complete = row["complete"]
    if type(complete) is not bool or (complete and not order):
        raise ValueError("a completed ranking requires at least one ID")

    result = {"ids": list(order), "complete": complete}
    if not complete:
        _text(row["reason"])
        result["reason"] = row["reason"]
    return {"result": result}


def _text(value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty description")

    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("expected UTF-8 text") from exc


def _convert(query: dict, row: dict, mode: str, timed: bool) -> dict:
    fields = {"id", mode}
    if mode == "ids":
        fields.add("complete")
        if row.get("complete") is False:
            fields.add("reason")
    if timed:
        fields.add("seconds")
    if row.keys() != fields or not isinstance(row[mode], list):
        raise ValueError(f"expected a list of {mode} and fields {sorted(fields)}")

    seconds = row.get("seconds")
    # Median latency can add two millisecond values before dividing by two.
    if timed and (not _number(seconds) or seconds < 0 or not _number(seconds * 2000)):
        raise ValueError("expected a finite nonnegative duration")

    ids = list(_index(query["candidates"]))
    ranking = _scores(ids, row[mode]) if mode == "scores" else _ranking(ids, row)
    return {"id": query["id"], "seconds": seconds, **ranking}


def _align(questions: list, rows: Iterable[dict], timed: bool) -> list:
    panel = _index(questions)
    converted = {}
    mode = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected a record with an ID")

        key = _identifier(row.get("id"))
        if key not in panel or key in converted:
            raise ValueError("question IDs must match the panel exactly")

        # Consume each record before the iterator can reuse its buffers.
        if mode is None:
            mode = "scores" if "scores" in row else "ids"
        converted[key] = _convert(panel[key], row, mode, timed)

    if len(converted) != len(panel):
        raise ValueError("question IDs must match the panel exactly")

    return [converted[key] for key in panel]


def write_external_report(
    panel: Path,
    rows: Iterable[dict],
    output: Path,
    *,
    panel_sha256: str,
    model: str,
    revision: str,
    preprocessing: str,
    max_tokens: int | None,
    timing_scope: str | None = None,
) -> None:
    """Write one external run for compare and JudgmentSession without overwriting files.

    Supply the digest recorded at scoring time. Use either full, higher-is-better
    scores or ordered IDs across the run. Omit seconds on every row for untimed runs.
    """
    questions, digest = load_panel(panel)
    if panel_sha256 != digest:
        raise ValueError("panel fingerprint mismatch")

    for text in (model, revision, preprocessing):
        _text(text)
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
        raise ValueError("expected a positive token limit or None")
    if timing_scope is not None:
        _text(timing_scope)

    report = {
        "kind": "external",
        "panel_sha256": digest,
        "model": model,
        "revision": revision,
        "preprocessing": preprocessing,
        "max_tokens": max_tokens,
        "timing_scope": timing_scope,
        "rows": _align(questions, rows, timing_scope is not None),
    }
    _publish(output, json.dumps(report, allow_nan=False), private=True)
