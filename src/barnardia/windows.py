"""In-process model callbacks for Rust ranking schedules."""

import json
from collections.abc import Callable
from typing import Any

from ._rust import run_local_json

LOCAL_FIELDS = {
    "query",
    "candidates",
    "window_size",
    "schedule",
    "stride",
    "quota",
    "second_quota",
    "top_k",
    "repair_window_size",
    "repair_min_replacements",
    "partition",
    "seed",
    "final_order",
    "truncate_candidate_chars",
}


class WindowReranker:
    """Rerank with a callable that orders one window of (ID, text) pairs at a time."""

    def __init__(self, rank_window: Callable[[str, list[tuple[str, str]]], list[str]]) -> None:
        self.rank_window = rank_window

    def rerank(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute the Rust schedule. The callable must return a full permutation of IDs."""
        unsupported = request.keys() - LOCAL_FIELDS
        if unsupported:
            raise ValueError(f"unsupported local schedule fields: {', '.join(sorted(unsupported))}")
        return json.loads(run_local_json(json.dumps(request, ensure_ascii=False), self.rank_window))
