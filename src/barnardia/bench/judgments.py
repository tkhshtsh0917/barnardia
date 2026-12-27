"""Apply cumulative binary judgments to a copy of a verified comparison panel."""

import json
from hashlib import sha256
from pathlib import Path

from barnardia.train.features.panels import validate_gain


def _unique_items(items: list[tuple[str, object]]) -> dict:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate field in judgments")
    return result


def _id(value: object) -> str | int:
    if type(value) not in (str, int):
        raise ValueError("judgments require string or integer IDs")
    return value


def supplement(path: Path, panel: list[dict], fingerprint: str) -> tuple[list[dict], dict]:
    """Fill only missing gains, keeping the ranking input and its fingerprint intact."""
    raw = path.read_bytes()
    payload = json.loads(raw, object_pairs_hook=_unique_items)
    if not isinstance(payload, dict) or set(payload) != {"panel_sha256", "criterion", "judgments"}:
        raise ValueError("expected panel_sha256, criterion and judgments")
    if payload["panel_sha256"] != fingerprint:
        raise ValueError("judgment panel fingerprint mismatch")

    criterion = payload["criterion"]
    if (
        not isinstance(criterion, str)
        or not criterion.strip()
        or any(row.get("gain_criterion", "gain") != criterion for row in panel)
    ):
        raise ValueError("judgment criterion must match the entire panel")
    records = payload["judgments"]
    if not isinstance(records, list):
        raise ValueError("expected a list of judgments")

    result = []
    documents = {}
    for row in panel:
        query = _id(row["id"])
        copies = [doc.copy() for doc in row["candidates"]]
        result.append({**row, "candidates": copies})
        for doc in copies:
            documents[query, _id(doc["id"])] = doc

    for record in records:
        if not isinstance(record, dict) or set(record) != {"query_id", "document_id", "gain"}:
            raise ValueError("expected query_id, document_id and gain per judgment")
        key = _id(record["query_id"]), _id(record["document_id"])
        if key not in documents:
            raise ValueError("unknown question or document in judgments")
        if documents[key]["gain"] is not None:
            raise ValueError("duplicate judgment or attempted gain overwrite")
        if record["gain"] is None:
            raise ValueError("omit unresolved judgments")
        validate_gain(record["gain"])
        documents[key]["gain"] = record["gain"]

    gains = [[doc["gain"] for doc in row["candidates"]] for row in result]
    encoded = json.dumps(gains, separators=(",", ":")).encode("ascii")
    return result, {
        "criterion": criterion,
        "applied": len(records),
        "sha256": sha256(raw).hexdigest(),
        "gains_sha256": sha256(encoded).hexdigest(),
    }
