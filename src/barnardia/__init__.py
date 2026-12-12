"""Python interface to the Barnardia Rust runtime."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from ._rust import (
    NativeCancellation,
    NativeClient,
    alpha_ndcg_at_k,
    ndcg_at_k,
    select_facility_location,
    select_mmr,
    select_required_coverage,
    select_udcg_fixed,
    select_xquad,
    udcg_fixed,
)
from .windows import WindowReranker


class Reranker:
    """Rerank candidates with a supported schedule through an HTTP endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        max_inflight: int | None = None,
    ) -> None:
        """Configure the endpoint, model, authentication, and shared HTTP concurrency.

        `base_url` includes the API prefix, such as `http://127.0.0.1:8000/v1`.
        `max_inflight` limits simultaneous HTTP attempts across calls to this
        instance. The per-query window limit is set in the request.
        """
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self._client = NativeClient(max_inflight)

    def rerank(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the result and per-window trace for a request."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("rerank cannot run inside an event loop; use await arerank(...) instead")
        return json.loads(
            self._client.rerank_json(
                json.dumps(request, ensure_ascii=False),
                self.base_url,
                self.model,
                self.api_key,
            )
        )

    async def arerank(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run reranking without blocking the asyncio event loop."""
        cancellation = NativeCancellation()

        def run() -> dict[str, Any]:
            return json.loads(
                self._client.rerank_json(
                    json.dumps(request, ensure_ascii=False),
                    self.base_url,
                    self.model,
                    self.api_key,
                    cancellation,
                )
            )

        try:
            return await asyncio.to_thread(run)
        except asyncio.CancelledError:
            cancellation.cancel()
            raise


__all__ = [
    "Reranker",
    "WindowReranker",
    "alpha_ndcg_at_k",
    "ndcg_at_k",
    "select_facility_location",
    "select_mmr",
    "select_required_coverage",
    "select_udcg_fixed",
    "select_xquad",
    "udcg_fixed",
]
