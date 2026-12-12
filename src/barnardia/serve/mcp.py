"""Expose the rerank tool over MCP stdio."""

import asyncio

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, StrictStr


class CandidateInput(BaseModel):
    """Validate ranking fields while retaining caller metadata."""

    model_config = ConfigDict(extra="allow")

    id: StrictStr
    text: StrictStr


class RankingResult(BaseModel):
    ids: list[str]
    provenance: list[str]
    complete: bool
    reason: str | None


def serve(service, host, port):
    server = FastMCP("Barnardia")

    @server.tool()
    async def rerank(query: str, candidates: list[CandidateInput], top_k: int | None = None) -> RankingResult:
        """Rank candidate documents with id and text fields for this query."""
        request = {"query": query, "candidates": [candidate.model_dump() for candidate in candidates]}
        if top_k is not None:
            request["top_k"] = top_k
        return RankingResult.model_validate(await asyncio.to_thread(service, request))

    server.run(transport="stdio")
