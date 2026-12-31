"""Exercise the installed server transports against a loopback model endpoint."""

import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from http_doubles import Handler

REQUEST = {
    "query": "q",
    "candidates": [
        {"id": "a", "text": "A", "gain": 1, "metadata": {"scores": [1, 0]}},
        {"id": "b", "text": "B"},
    ],
    "top_k": 2,
}


FAILING_MODEL = """
from unittest.mock import patch
from barnardia.cli import main

def fail(query, documents):
    raise ValueError("model could not score this window")

with patch("barnardia.rerank.embedding.load_ranker", return_value=fail):
    main()
"""


@contextmanager
def network_server(protocol, options, *, runner=None):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    module = ("-m", "barnardia") if runner is None else ("-c", runner)
    process = subprocess.Popen(
        [sys.executable, "-I", *module, "serve", protocol, "--port", str(port), *options],
        env={**os.environ, "BARNARDIA_API_KEY": ""},
    )
    try:
        deadline = time.monotonic() + 12
        while True:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        yield port
    finally:
        process.terminate()
        process.wait(timeout=5)


@pytest.fixture
def endpoint_options():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as upstream:
        thread = threading.Thread(target=upstream.serve_forever)
        thread.start()
        try:
            yield ["--base-url", f"http://127.0.0.1:{upstream.server_port}/v1", "--model", "test"]
        finally:
            upstream.shutdown()
            thread.join()


def test_bench_times_the_scheduled_endpoint(endpoint_options):
    with TemporaryDirectory() as directory:
        panel = Path(directory) / "judged.jsonl"
        output = Path(directory) / "scores"
        docs = [dict(doc, gain=i) for i, doc in enumerate(REQUEST["candidates"])]
        panel.write_text(json.dumps({"id": "q1", "query": "q", "candidates": docs}) + "\n")
        command = [
            sys.executable,
            "-I",
            "-m",
            "barnardia",
            "bench",
            "--kind",
            "endpoint",
            "--schedule",
            "top_window",
            "--window-size",
            "2",
            *endpoint_options,
            "--output",
            str(output),
            str(panel),
        ]
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            timeout=10,
            env={**os.environ, "BARNARDIA_API_KEY": ""},
        )
        report = json.loads((output / "judged.json").read_text())

        assert report["panel_sha256"] == hashlib.sha256(panel.read_bytes()).hexdigest()
        assert report["summary"]["ndcg_at_10"] == 1.0
        assert report["summary"]["complete_queries"] == 1
        assert report["summary"]["latency_ms"]["p95"] > 0


def http_rerank(port, payload):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/rerank",
        json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.load(response)


def test_http(endpoint_options):
    with network_server("http", endpoint_options) as port:
        assert http_rerank(port, REQUEST)["ids"] == ["b", "a"]
        with pytest.raises(urllib.error.HTTPError) as caught:
            http_rerank(port, {**REQUEST, "top_k": -1})
        assert caught.value.code == 400


def test_http_local_model_error_is_internal():
    with network_server("http", ["--head", "unused.pt"], runner=FAILING_MODEL) as port:
        with pytest.raises(urllib.error.HTTPError) as caught:
            http_rerank(port, REQUEST)
        with caught.value as response:
            assert response.code == 500
            assert json.load(response) == {"error": "ranking failed"}


@pytest.mark.skipif(find_spec("grpc") is None, reason="requires grpc extra")
def test_grpc(endpoint_options):
    import grpc
    from google.protobuf.json_format import MessageToDict, ParseDict
    from google.protobuf.struct_pb2 import Struct

    with (
        network_server("grpc", endpoint_options) as port,
        grpc.insecure_channel(f"127.0.0.1:{port}") as channel,
    ):
        rerank = channel.unary_unary(
            "/barnardia.v1.Reranker/Rerank",
            request_serializer=Struct.SerializeToString,
            response_deserializer=Struct.FromString,
        )
        assert MessageToDict(rerank(ParseDict(REQUEST, Struct()), timeout=5))["ids"] == ["b", "a"]

        for invalid in (0.5, float("inf"), float("nan")):
            message = ParseDict(REQUEST, Struct())
            message["top_k"] = invalid
            with pytest.raises(grpc.RpcError) as caught:
                rerank(message, timeout=5)
            assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        assert MessageToDict(rerank(ParseDict(REQUEST, Struct()), timeout=5))["complete"]


@pytest.mark.skipif(find_spec("grpc") is None, reason="requires grpc extra")
def test_grpc_local_model_error_is_internal():
    import grpc
    from google.protobuf.json_format import ParseDict
    from google.protobuf.struct_pb2 import Struct

    with (
        network_server("grpc", ["--head", "unused.pt"], runner=FAILING_MODEL) as port,
        grpc.insecure_channel(f"127.0.0.1:{port}") as channel,
    ):
        rerank = channel.unary_unary(
            "/barnardia.v1.Reranker/Rerank",
            request_serializer=Struct.SerializeToString,
            response_deserializer=Struct.FromString,
        )

        with pytest.raises(grpc.RpcError) as caught:
            rerank(ParseDict(REQUEST, Struct()), timeout=5)
        assert caught.value.code() == grpc.StatusCode.INTERNAL


@pytest.mark.skipif(find_spec("mcp") is None, reason="requires mcp extra")
def test_mcp_stdio(endpoint_options):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def exchange() -> None:
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-m", "barnardia", "serve", "mcp", *endpoint_options]
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            (tool,) = (await session.list_tools()).tools
            assert tool.name == "rerank"
            schema = tool.inputSchema
            assert schema["additionalProperties"] is False
            assert "top_k" not in schema["required"]
            assert schema["properties"]["top_k"] == {"title": "Top K", "type": "integer"}
            result = await session.call_tool("rerank", REQUEST)
            assert not result.isError
            assert result.structuredContent["ids"] == ["b", "a"]
            omitted = await session.call_tool("rerank", {k: v for k, v in REQUEST.items() if k != "top_k"})
            assert omitted.structuredContent == result.structuredContent
            invalid = await session.call_tool("rerank", {**REQUEST, "candidates": [{"id": 1, "text": "A"}]})
            assert invalid.isError
            for invalid_field in (
                {"top_k": True},
                {"top_k": "1"},
                {"top_k": 1.0},
                {"top_k": None},
                {"schedule": "deal"},
            ):
                invalid = await session.call_tool("rerank", {**REQUEST, **invalid_field})
                assert invalid.isError, invalid_field

    asyncio.run(asyncio.wait_for(exchange(), 20))


def test_http_limits_apply_to_every_request(endpoint_options: list[str]) -> None:
    """A zero send budget returns a partial result and cannot be raised by a caller."""
    with network_server("http", [*endpoint_options, "--max-http-attempts", "0"]) as port:
        result = http_rerank(port, REQUEST)
        assert result["complete"] is False
        assert result["reason"]
        assert result["ids"] == ["a", "b"]

        with pytest.raises(urllib.error.HTTPError) as caught:
            http_rerank(port, {**REQUEST, "max_http_attempts": 1})
        assert caught.value.code == 400
