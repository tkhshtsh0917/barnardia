"""Read and fingerprint ordered candidate panels."""

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any


def normalize_question(text: str) -> str:
    """Normalize question text for overlap checks across splits."""
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_panel(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]

    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("panel requires unique question IDs")

    for row in rows:
        docs = row["candidates"]
        if not docs or len({doc["id"] for doc in docs}) != len(docs):
            raise ValueError(f"expected unique, nonempty candidates for {row['id']}")
        if not all(doc["gain"] in (None, 0, 1) for doc in docs):
            raise ValueError("expected binary judgments or null")

    return rows, hashlib.sha256(raw).hexdigest()
