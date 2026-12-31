"""Share HTTP execution limits across endpoint commands."""

import argparse
import sys

_LIMITS = {
    "max_inflight": "Concurrent upstream HTTP attempts across this client",
    "max_concurrency": "Concurrent windows per query for parallel schedules",
    "max_calls": "Logical model calls per query",
    "max_http_attempts": "Generation HTTP attempts per query including retries",
    "deadline_ms": "Overall upstream execution deadline in milliseconds",
    "timeout_ms": "Timeout per HTTP attempt in milliseconds",
    "max_retries": "Retries per window (default 0)",
}


def add_limits(parser: argparse.ArgumentParser) -> None:
    """Register explicit limits without overriding runtime defaults."""
    group = parser.add_argument_group("Upstream HTTP limits")
    for field, description in _LIMITS.items():
        group.add_argument("--" + field.replace("_", "-"), type=int, action="append", help=description)


def endpoint_limits(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, int]:
    """Reject invalid endpoints and values before loading models or binding sockets."""
    limits = {}
    for key in _LIMITS:
        values = vars(args)[key]
        if values is None:
            continue
        if len(values) > 1:
            parser.error(f"--{key.replace('_', '-')} can only be specified once")
        limits[key] = values[0]

    if limits and (args.head or args.cross_encoder):
        parser.error("upstream HTTP limits require an endpoint")

    for key, value in limits.items():
        minimum = 0 if key in {"max_retries", "max_calls", "max_http_attempts"} else 1
        if not minimum <= value <= sys.maxsize:
            parser.error(f"--{key.replace('_', '-')} must be between {minimum} and {sys.maxsize}")

    return limits


def request_limits(limits: dict[str, int]) -> dict[str, int]:
    """Keep the shared client limit out of individual requests."""
    return {key: value for key, value in limits.items() if key != "max_inflight"}


def validate_request_limits(
    parser: argparse.ArgumentParser, request: dict, limits: dict[str, int], *, local: bool
) -> None:
    """Validate top-level JSON settings before creating any backend."""
    fields = request.keys() & _LIMITS.keys()
    if local and fields:
        parser.error("upstream HTTP limits require an endpoint")
    if "max_inflight" in fields:
        parser.error("use --max-inflight to configure the HTTP client")
    conflicts = fields & limits.keys()
    if conflicts:
        parser.error(f"limit specified in both JSON and flags: {min(conflicts)}")
