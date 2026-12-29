"""Reject ambiguous HTTP bodies before sending a window to the model."""

import json
import socket
from http.client import HTTPConnection

from test_serving import REQUEST, network_server

OPTIONS = ["--model", "test", "--base-url", "http://127.0.0.1:1/v1"]
BODY = json.dumps(REQUEST).encode()
PATH = "/v1/rerank"
RUNNER = """
from unittest.mock import patch
from barnardia.cli import main

with patch("barnardia.serve.RankingService.__call__", return_value={"called": True}):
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
    with network_server("http", OPTIONS, runner=RUNNER) as port:
        for lengths, status in cases:
            with subtests.test(lengths=lengths):
                assert post(port, BODY, *lengths)[0] == status

        assert post(port, BODY, size, chunked=True)[0] == 400
        assert post(port, BODY, size)[0] == 200


def test_http_rejects_ambiguous_json(subtests) -> None:
    with network_server("http", OPTIONS, runner=RUNNER) as port:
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
    with network_server("http", OPTIONS, runner=RUNNER) as port:
        assert post(port, b"", "0", path=PATH + "?token=synthetic-private")[0] == 404
        status, error = post(port, b"", "synthetic-private")
    assert b"synthetic-private" not in error
    assert status == 400
    assert "synthetic-private" not in capfd.readouterr().err
