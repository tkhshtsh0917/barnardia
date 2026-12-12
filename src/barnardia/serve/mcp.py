"""Expose the rerank tool over MCP stdio."""

import asyncio

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr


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


class RankingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: StrictStr
    candidates: list[CandidateInput]
    top_k: StrictInt | None = None


def serve(service, host, port):
    server = Server("Barnardia")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="rerank",
                description="Rank candidate documents with id and text fields for this query.",
                inputSchema=RankingRequest.model_json_schema(),
                outputSchema=RankingResult.model_json_schema(),
            )
        ]

    @server.call_tool()
    async def call_tool(name, arguments):
        if name != "rerank":
            raise ValueError("unknown tool")
        request = RankingRequest.model_validate(arguments).model_dump(exclude_unset=True)
        result = await asyncio.to_thread(service, request)
        return RankingResult.model_validate(result).model_dump()

    async def run():
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())

    asyncio.run(run())
