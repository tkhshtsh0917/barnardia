"""Run the standard HTTP parser against deterministic wire responses."""

from http.client import HTTPConnection, HTTPResponse, IncompleteRead
from io import BytesIO
from unittest.mock import Mock

import pytest

from barnardia.decision import SystemOne

BODY = b'{"answers":{"yes":{"type":"noul","noul":1}}}'
QUESTIONS = {"yes": ("Ready?", "No", "Yes")}


def predict(monkeypatch, headers, body=BODY, endpoint="http://localhost", expected=("localhost", 80)):
    wire = BytesIO(b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n\r\n" + body)
    socket = Mock()
    socket.makefile.return_value = wire
    response = HTTPResponse(socket)
    response.begin()

    def request(connection, *args):
        assert (connection.host, connection.port) == expected

    monkeypatch.setattr(HTTPConnection, "request", request)
    monkeypatch.setattr(HTTPConnection, "getresponse", lambda _: response)

    return SystemOne(endpoint).predict({}, QUESTIONS)


@pytest.mark.parametrize(("scheme", "port"), [("http", 80), ("https", 443), ("http", 8099)])
def test_ipv6_port(monkeypatch, scheme, port):
    suffix = ":8099" if port == 8099 else ""
    endpoint = f"{scheme}://[::1]{suffix}/v1/systemone"
    headers = f"Content-Length: {len(BODY)}".encode()

    assert predict(monkeypatch, headers, endpoint=endpoint, expected=("::1", port)) == {"yes": 1}


@pytest.mark.parametrize(
    ("length", "error"),
    [(len(BODY) + 1, "incomplete"), (1048577, "exceeds"), (-1, "invalid"), ("44, 44", "invalid")],
)
def test_reject_bad_length_even_with_complete_json(monkeypatch, length, error):
    with pytest.raises(ValueError, match=error):
        predict(monkeypatch, f"Content-Length: {length}".encode())


def test_chunked_body_requires_final_chunk(monkeypatch):
    chunk = b"%x\r\n" % len(BODY) + BODY + b"\r\n"
    header = b"Transfer-Encoding: chunked"

    assert predict(monkeypatch, header, chunk + b"0\r\n\r\n") == {"yes": 1}
    with pytest.raises(IncompleteRead):
        predict(monkeypatch, header, chunk)
    with pytest.raises(ValueError, match="invalid"):
        predict(monkeypatch, header + b"\r\nContent-Length: 44", chunk)


def test_enforce_limit_without_declared_length(monkeypatch):
    body = BODY.ljust(1024 * 1024)
    assert predict(monkeypatch, b"Connection: close", body) == {"yes": 1}
    with pytest.raises(ValueError, match="exceeds"):
        predict(monkeypatch, b"Connection: close", body + b" ")


@pytest.mark.parametrize("encoding", [b"gzip", b"gzip, chunked", b"chunked\r\nTransfer-Encoding: gzip"])
def test_unsupported_transfer_encoding(encoding, monkeypatch):
    with pytest.raises(ValueError, match="transfer encoding"):
        predict(monkeypatch, b"Transfer-Encoding: " + encoding)
