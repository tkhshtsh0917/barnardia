"""Local REST transport for the shared ranking service."""

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from barnardia._json import unique_fields

MAX_BODY = 4 * 1024 * 1024


def _finite_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("expected a finite number")
    return number


def _body_length(handler: BaseHTTPRequestHandler) -> int:
    lengths = handler.headers.get_all("Content-Length", [])
    if "Transfer-Encoding" in handler.headers or len(lengths) > 1:
        raise ValueError("expected one fixed length")
    if not lengths:
        return -1

    value = lengths[0].strip(" \t")
    if not value.isascii() or not value.isdecimal():
        raise ValueError("invalid length")
    return int(value)


def _validate_unicode(value: object) -> None:
    # JSON escapes can introduce lone surrogates after the UTF-8 decode.
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, dict):
        for key, item in value.items():
            key.encode("utf-8")
            _validate_unicode(item)
    elif isinstance(value, list):
        for item in value:
            _validate_unicode(item)


def _read_json(handler: BaseHTTPRequestHandler, length: int) -> object:
    body = handler.rfile.read(length)
    if len(body) != length:
        raise ValueError("incomplete request")

    data = json.loads(
        body.decode("utf-8"),
        object_pairs_hook=unique_fields,
        parse_constant=_finite_number,
        parse_float=_finite_number,
    )
    _validate_unicode(data)
    return data


def serve(service, host, port):
    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, format: str, *args: object) -> None:
            # The default access and error logs can include the entire request target.
            pass

        def reply(self, status, value):
            try:
                body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            except (TypeError, ValueError, RecursionError, OverflowError):
                status = 500
                body = b'{"error": "ranking failed"}'

            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                # The client may have disconnected during scoring.
                self.close_connection = True

        def do_POST(self):
            if self.path != "/v1/rerank":
                return self.reply(404, {"error": "unknown path"})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "expected application/json"})

            try:
                length = _body_length(self)
                if not 0 <= length <= MAX_BODY:
                    return self.reply(413, {"error": "supply a body of up to 4 MiB"})
                data = _read_json(self, length)
            except TimeoutError:
                return self.reply(408, {"error": "request body timed out"})
            except (ValueError, RecursionError, OSError):
                return self.reply(400, {"error": "invalid request body or length"})

            try:
                result = service(data)
            except ValueError:
                return self.reply(400, {"error": "invalid ranking request"})
            except Exception:
                return self.reply(500, {"error": "ranking failed"})

            self.reply(200, result)

    with ThreadingHTTPServer((host, port), Handler) as server:
        server.serve_forever()
