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

    def record(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return a result and ordered window observations for offline replay.

        Protect traces as sensitive data. Hashes detect accidental changes
        and do not authenticate inputs or model outputs.
        """
        calls = []

        def observe(query, pairs):
            fingerprint = _fingerprint(pairs)
            expected = sorted(key for key, _ in pairs)
            ids = self.rank_window(query, pairs)
            _validate_order(ids, expected)
            calls.append({"window": fingerprint, "ids": list(ids)})
            return ids

        digest = _fingerprint(request)
        result = WindowReranker(observe).rerank(request)
        return {"result": result, "trace": {"format": "local-v1", "request": digest, "calls": calls}}

    @staticmethod
    def replay(request: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
        """Rerun the Rust schedule without invoking a model."""
        if not isinstance(trace, dict) or trace.get("format") != "local-v1":
            raise ValueError("invalid local trace format")
        if trace.get("request") != _fingerprint(request) or not isinstance(trace.get("calls"), list):
            raise ValueError("local trace does not match request")

        calls = iter(trace["calls"])

        def observe(query, pairs):
            call = next(calls, None)
            if not isinstance(call, dict) or call.get("window") != _fingerprint(pairs):
                raise ValueError("local trace does not match window")
            ids = call.get("ids")
            _validate_order(ids, sorted(key for key, _ in pairs))
            return ids

        result = WindowReranker(observe).rerank(request)
        if any(True for _ in calls):
            raise ValueError("unused local trace calls")
        return result


def _fingerprint(value: Any) -> str:
    from hashlib import sha256

    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def _validate_order(ids, expected):
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("invalid recorded IDs")
    if sorted(ids) != expected:
        raise ValueError("recorded IDs must be a permutation")
