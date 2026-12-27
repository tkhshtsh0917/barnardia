"""Read and fingerprint ordered candidate panels."""

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any


def normalize_question(text: str) -> str:
    """Normalize question text for overlap checks across splits."""
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def validate_gain(gain: object) -> None:
    """Accept unjudged candidates and strictly binary integer labels."""
    if gain is not None and (type(gain) is not int or gain not in (0, 1)):
        raise ValueError("expected an integer 0 or 1, or null for an unjudged candidate")


def unique_fields(items: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous JSON objects before a repeated key can hide a gain or ID."""
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate field in JSON object")
    return result


def load_panel(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    rows = [json.loads(line, object_pairs_hook=unique_fields) for line in raw.splitlines()]

    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("panel requires unique question IDs")

    for row in rows:
        docs = row["candidates"]
        if not docs or len({doc["id"] for doc in docs}) != len(docs):
            raise ValueError(f"expected unique, nonempty candidates for {row['id']}")
        for doc in docs:
            validate_gain(doc["gain"])

    return rows, hashlib.sha256(raw).hexdigest()
