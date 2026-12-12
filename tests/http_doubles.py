"""Local HTTP endpoints for exercising model and transport behavior."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        self.server.last_request_length = length
        self.server.last_request = json.loads(self.rfile.read(length))
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": json.dumps({"ranking": ["D2", "D1"]})},
                        "finish_reason": "stop",
                    }
                ]
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


class KeepAliveHandler(Handler):
    protocol_version = "HTTP/1.1"
    ports: list[int] = []

    def do_POST(self) -> None:
        self.ports.append(self.client_address[1])
        super().do_POST()
        if len(self.ports) == 2:
            self.close_connection = True


class SlowHandler(Handler):
    entered = threading.Event()
    calls = 0

    def do_POST(self) -> None:
        type(self).calls += 1
        self.entered.set()
        time.sleep(0.3)
        super().do_POST()


class CancelHandler(Handler):
    entered = threading.Event()
    release = threading.Event()
    calls = 0
    lock = threading.Lock()

    def do_POST(self) -> None:
        with self.lock:
            type(self).calls += 1
            first = self.calls == 1
        if first:
            self.entered.set()
            self.release.wait(3)
        try:
            super().do_POST()
        except (BrokenPipeError, ConnectionResetError):
            pass


class PartialHandler(Handler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": json.dumps({"ranking": ["D2", "D2", "D999"]})},
                        "finish_reason": "stop",
                    }
                ]
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class VariableHandler(Handler):
    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        candidates = json.loads(payload["messages"][1]["content"])["candidates"]
        ids = [candidate["id"] for candidate in reversed(candidates)]
        body = json.dumps(
            {"choices": [{"message": {"content": json.dumps({"ranking": ids})}, "finish_reason": "stop"}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TokenizeHandler(Handler):
    def do_POST(self) -> None:
        if self.path != "/tokenize":
            super().do_POST()
            return
        self.server.tokenize_request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.dumps({"count": 2, "max_model_len": 1026, "tokens": [1, 2]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class FirstTokenHandler(Handler):
    def do_POST(self) -> None:
        self.server.last_request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": "B"},
                        "finish_reason": "length",
                        "logprobs": {
                            "content": [
                                {
                                    "top_logprobs": [
                                        {"token": "token_id:32", "logprob": -1.2},
                                        {"token": "token_id:33", "logprob": -0.4},
                                    ]
                                }
                            ]
                        },
                    }
                ]
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class InvalidThenValidHandler(Handler):
    calls = 0

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        type(self).calls += 1
        ranking = ["D1", "D1"] if self.calls == 1 else ["D2", "D1"]
        body = json.dumps(
            {"choices": [{"message": {"content": json.dumps({"ranking": ranking})}, "finish_reason": "stop"}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
