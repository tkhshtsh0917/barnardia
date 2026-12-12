"""Expose the rerank tool over MCP stdio."""

import asyncio
from collections.abc import Callable
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr, TypeAdapter, with_config
from typing_extensions import NotRequired, TypedDict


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


@with_config(ConfigDict(extra="forbid"))
class RankingRequest(TypedDict):
    """Describe the tool arguments, allowing omission of the result count."""

    query: StrictStr
    candidates: list[CandidateInput]
    top_k: NotRequired[StrictInt]


RANKING_REQUEST = TypeAdapter(RankingRequest)


def serve(service: Callable[[dict[str, Any]], dict[str, Any]], host: str, port: int) -> None:
    """Run the ranking service as an MCP stdio subprocess."""
    server = Server("Barnardia")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="rerank",
                description="Rank candidate documents with id and text fields for this query.",
                inputSchema=RANKING_REQUEST.json_schema(),
                outputSchema=RankingResult.model_json_schema(),
            )
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name != "rerank":
            raise ValueError("unknown tool")
        request = RANKING_REQUEST.dump_python(RANKING_REQUEST.validate_python(arguments))
        result = await asyncio.to_thread(service, request)
        return RankingResult.model_validate(result).model_dump()

    async def run() -> None:
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())

    asyncio.run(run())
