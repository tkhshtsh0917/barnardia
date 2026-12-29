"""Reject ambiguous HTTP bodies before sending a window to the model."""

import json
import socket
from http.client import HTTPConnection

from test_serving import REQUEST, network_server

OPTIONS = ["--model", "test", "--base-url", "http://127.0.0.1:1/v1"]
BODY = json.dumps(REQUEST).encode()
PATH = "/v1/rerank"


def service_runner(action: str = 'return_value={"called": True}') -> str:
    return f"""
from unittest.mock import patch
from barnardia.cli import main

with patch("barnardia.serve.RankingService.__call__", {action}):
    main()
"""


def post(port: int, body: bytes, *lengths: str, path: str = PATH, chunked: bool = False) -> tuple[int, bytes]:
    client = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        client.putrequest("POST", path)
        client.putheader("Content-Type", "application/json")
        for length in lengths:
            client.putheader("Content-Length", length)
        if chunked:
            client.putheader("Transfer-Encoding", "chunked")
        client.endheaders(body)
        client.sock.shutdown(socket.SHUT_WR)
        response = client.getresponse()
        return response.status, response.read()
    finally:
        client.close()


def test_http_requires_one_complete_body(subtests) -> None:
    size = str(len(BODY))
    cases = [
        ((), 413),
        (("4194305",), 413),
        ((str(len(BODY) + 1),), 400),
        ((size, size), 400),
        (("+" + size,), 400),
    ]
    with network_server("http", OPTIONS, runner=service_runner()) as port:
        for lengths, status in cases:
            with subtests.test(lengths=lengths):
                assert post(port, BODY, *lengths)[0] == status

        assert post(port, BODY, size, chunked=True)[0] == 400
        assert post(port, BODY, size)[0] == 200


def test_http_rejects_ambiguous_json(subtests) -> None:
    with network_server("http", OPTIONS, runner=service_runner()) as port:
        for body in (
            b'{"query":"hidden",' + BODY[1:],
            BODY.replace(b'"id": "a"', b'"id":"x","id":"a"'),
            BODY.replace(b"[1, 0]", b"[NaN, 0]"),
            BODY.replace(b"[1, 0]", b"[1e999, 0]"),
            BODY[:10],
        ):
            with subtests.test(body=body):
                assert post(port, body, str(len(body)))[0] == 400


def test_http_does_not_echo_invalid_headers_or_log_query_strings(capfd) -> None:
    with network_server("http", OPTIONS, runner=service_runner()) as port:
        assert post(port, b"", "0", path=PATH + "?token=synthetic-private")[0] == 404
        status, error = post(port, b"", "synthetic-private")
    assert b"synthetic-private" not in error
    assert status == 400
    assert "synthetic-private" not in capfd.readouterr().err


def test_http_rejects_invalid_unicode_before_ranking(subtests) -> None:
    with network_server("http", OPTIONS, runner=service_runner()) as port:
        for field in ("id", "text", "query", "key", "value"):
            for invalid in ("\ud800", "\udfff"):
                doc = {"id": "a", "text": "orange"}
                request = {"query": "fruit", "candidates": [doc]}
                if field == "query":
                    request[field] = invalid
                elif field in {"id", "text"}:
                    doc[field] = invalid
                else:
                    doc["metadata"] = {invalid: 1} if field == "key" else {"nested": [invalid]}

                body = json.dumps(request).encode()
                with subtests.test(field=field, code=ord(invalid)):
                    assert post(port, body, str(len(body)))[0] == 400

        for escaped in (True, False):
            body = json.dumps(dict(REQUEST, query="果物🍊"), ensure_ascii=escaped).encode()
            assert post(port, body, str(len(body)))[0] == 200


def test_http_accepts_four_mib_and_rejects_other_encodings() -> None:
    with network_server("http", OPTIONS, runner=service_runner()) as port:
        body = BODY.ljust(4 * 1024 * 1024)
        assert post(port, body, str(len(body)))[0] == 200
        for invalid in (b"\xff", b"\xef\xbb\xbf" + BODY, BODY.decode().encode("utf-16")):
            assert post(port, invalid, str(len(invalid)))[0] == 400


def test_http_maps_body_timeout_to_408() -> None:
    runner = """
from unittest.mock import patch
from barnardia.cli import main
from barnardia.serve import http

def read_with_short_timeout(handler, length):
    handler.connection.settimeout(0.25)
    return read_body(handler, length)

read_body = http._read_json
with patch.object(http, "_read_json", read_with_short_timeout):
    main()
"""
    with network_server("http", OPTIONS, runner=runner) as port:
        client = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            client.request("POST", PATH, b"{", {"Content-Type": "application/json", "Content-Length": "2"})
            response = client.getresponse()
            assert response.status == 408
            assert json.load(response) == {"error": "request body timed out"}
        finally:
            client.close()


def test_http_does_not_disclose_service_errors_or_partial_responses(capfd) -> None:
    for action, status, error in (
        ('side_effect=ValueError("private-detail")', 400, "invalid ranking request"),
        ('return_value={"ids": ["private-detail" + chr(0xD800)]}', 500, "ranking failed"),
    ):
        runner = service_runner(action)
        with network_server("http", OPTIONS, runner=runner) as port:
            code, body = post(port, BODY, str(len(BODY)))
            assert code == status
            assert json.loads(body) == {"error": error}
    assert "private-detail" not in capfd.readouterr().err
