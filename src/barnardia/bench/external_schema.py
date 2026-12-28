"""Shared checks for external predictions and their serialized benchmark format."""

from __future__ import annotations

import math


def _utf8(value: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("expected UTF-8 text") from exc


def identifier(value: object) -> str | int:
    if type(value) not in (str, int):
        raise ValueError("expected a string or integer ID")
    if isinstance(value, str):
        _utf8(value)

    return value


def description(value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty description")
    _utf8(value)


def finite_number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_seconds(seconds: object) -> None:
    # Median latency can add two millisecond values before dividing by two.
    if not finite_number(seconds) or seconds < 0 or not finite_number(seconds * 2000):
        raise ValueError("expected a finite nonnegative latency duration")


def validate_metadata(
    model: str, revision: str, preprocessing: str, max_tokens: int | None, timing_scope: str | None
) -> None:
    for text in (model, revision, preprocessing):
        description(text)
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
        raise ValueError("expected a positive token limit or None")
    if timing_scope is not None:
        description(timing_scope)


def _validate_result(result: dict) -> None:
    if not isinstance(result, dict) or type(result.get("complete")) is not bool:
        raise ValueError("expected a ranked result and completion flag")

    fields = {"ids", "complete"}
    if not result["complete"]:
        fields.add("reason")
        description(result.get("reason"))

    if result.keys() != fields or not isinstance(result["ids"], list):
        raise ValueError("unexpected ranked result fields")
    if result["complete"] and not result["ids"]:
        raise ValueError("a completed ranking requires at least one ID")


def validate_external_report(report: dict, panel: list[dict]) -> None:
    """Check the run format before the common reader resolves IDs and positions."""
    if "timing_scope" not in report or "max_tokens" not in report:
        raise ValueError("expected external timing scope and token limit")
    validate_metadata(
        report.get("model"),
        report.get("revision"),
        report.get("preprocessing"),
        report["max_tokens"],
        report["timing_scope"],
    )

    ranked = "result" in report["rows"][0]
    fields = {"id", "seconds", "result"} if ranked else {"id", "seconds", "ids", "scores"}
    for query, row in zip(panel, report["rows"], strict=True):
        identifier(query["id"])
        for doc in query["candidates"]:
            identifier(doc["id"])

        if row.keys() != fields:
            raise ValueError("expected one consistent external ranking or score format")
        if report["timing_scope"] is not None:
            validate_seconds(row["seconds"])

        if ranked:
            _validate_result(row["result"])
        else:
            scores = row["scores"]
            if (
                not isinstance(scores, dict)
                or scores.keys() != {"score"}
                or not isinstance(scores["score"], list)
            ):
                raise ValueError("expected an external score list")
