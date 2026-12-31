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
        group.add_argument("--" + field.replace("_", "-"), type=int, help=description)


def endpoint_limits(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, int]:
    """Reject invalid endpoints and values before loading models or binding sockets."""
    limits = {key: vars(args)[key] for key in _LIMITS if vars(args)[key] is not None}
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
