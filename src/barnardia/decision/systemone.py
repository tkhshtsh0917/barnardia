"""Synchronous llama.cpp System One binary decisions."""

import json
import math
from collections.abc import Mapping
from http.client import HTTPConnection, HTTPResponse, HTTPSConnection
from urllib.parse import urlsplit


class SystemOne:
    """Send shared state and named binary criteria to a trusted decision server."""

    def __init__(self, endpoint: str, *, timeout: float = 30.0) -> None:
        url = urlsplit(endpoint)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.fragment
            or url.query
            or url.port == 0
        ):
            raise ValueError("expected an HTTP(S) endpoint without credentials or query")

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")

        self._url = url
        self._timeout = timeout

    def predict(
        self,
        state: Mapping[str, object],
        questions: Mapping[str, tuple[str, str, str]],
    ) -> dict[str, float]:
        """Return true scores. Each question supplies instructions, false and true criteria."""
        if not questions:
            raise ValueError("at least one question is required")

        prompts = {}
        for key, parts in questions.items():
            if (
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(parts, tuple)
                or len(parts) != 3
                or not all(isinstance(s, str) and s.strip() for s in parts)
            ):
                raise ValueError("expected a question name and three nonempty strings")

            instructions, negative, positive = parts
            prompts[key] = {
                "type": "noul",
                "instructions": instructions,
                "criteria": {"false": negative, "true": positive},
            }

        body = json.dumps({"state": dict(state), "questions": prompts}, ensure_ascii=False, allow_nan=False)
        return _scores(self._post(body.encode()), set(prompts))

    def _post(self, body: bytes) -> bytes:
        url = self._url
        transport = HTTPSConnection if url.scheme == "https" else HTTPConnection
        assert url.hostname is not None
        connection = transport(url.hostname, url.port or transport.default_port, timeout=self._timeout)
        try:
            connection.request("POST", url.path or "/", body, {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                return _read_response(response)
        finally:
            connection.close()


def _read_response(response: HTTPResponse) -> bytes:
    if response.status != 200:
        raise RuntimeError(f"decision server returned HTTP {response.status}")

    limit = 1024 * 1024
    transfer = response.getheader("Transfer-Encoding")
    if transfer is not None and (transfer.lower() != "chunked" or not response.chunked):
        raise ValueError("unsupported decision transfer encoding")

    raw = response.getheader("Content-Length")
    if raw is not None:
        if transfer is not None or not raw.strip().isascii() or not raw.strip().isdigit():
            raise ValueError("invalid decision response length")
        if int(raw) > limit:
            raise ValueError("decision response exceeds 1 MiB")

    body = response.read(limit + 1)
    if len(body) > limit:
        raise ValueError("decision response exceeds 1 MiB")
    if raw is not None and len(body) != int(raw):
        raise ValueError("incomplete decision response")
    return body


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate decision response field")
    return result


def _scores(data: bytes, expected: set[str]) -> dict[str, float]:
    result = json.loads(data, object_pairs_hook=_unique)
    answers = result.get("answers") if isinstance(result, dict) else None
    if not isinstance(answers, dict) or answers.keys() != expected:
        raise ValueError("decision response does not match requested questions")

    scores = {}
    for key, answer in answers.items():
        if not isinstance(answer, dict) or answer.get("type") != "noul":
            raise ValueError("expected a binary decision")
        value = answer.get("noul")
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("expected a probability in [0, 1]")
        scores[key] = float(value)
    return scores
