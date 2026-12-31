"""Single-request reranking from command arguments, a file, or standard input."""

import argparse
import json
import os
import sys
from pathlib import Path

from barnardia._json import unique_fields
from barnardia.rerank.limits import endpoint_limits, request_limits, validate_request_limits

from .backend import LocalBackend, add_backend_options, endpoint, schedule_options, validate_cross_options


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="barnardia rerank", description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Read the request JSON from a file")
    source.add_argument("--query", help="Query for the supplied candidate texts")
    parser.add_argument("--candidate", action="append", help="Candidate text, in input order (repeatable)")
    parser.add_argument("--top-k", type=int, help="Result count for --query")
    add_backend_options(parser)
    args = parser.parse_args(argv)
    validate_cross_options(parser, args)
    limits = endpoint_limits(parser, args)

    if args.head and args.base_url:
        parser.error("--head and --base-url cannot be combined")
    if (
        args.query is None
        and not args.cross_encoder
        and any(x is not None for x in (args.window_size, args.schedule, args.quota))
    ):
        parser.error("use schedule fields in the JSON request or supply --query")
    if args.encoder and not args.head:
        parser.error("--encoder requires --head")
    if args.query is None and (args.candidate or args.top_k is not None):
        parser.error("--candidate and --top-k require --query")

    try:
        if args.query is None:
            request = json.loads(
                args.input.read_text() if args.input else sys.stdin.read(), object_pairs_hook=unique_fields
            )
        else:
            if (
                not args.query.strip()
                or not args.candidate
                or any(not text.strip() for text in args.candidate)
            ):
                parser.error("supply a nonempty query and at least one nonempty --candidate")
            count = len(args.candidate)
            k = count if args.top_k is None else args.top_k
            if not 1 <= k <= count:
                parser.error("--top-k must be between one and the candidate count")
            request = {
                "query": args.query,
                "candidates": [{"id": str(i), "text": text} for i, text in enumerate(args.candidate, 1)],
                "top_k": k,
                **({} if args.cross_encoder else schedule_options(args)),
            }

        if not isinstance(request, dict):
            parser.error("expected a request object")
        validate_request_limits(parser, request, limits, local=bool(args.head or args.cross_encoder))

        if args.cross_encoder:
            from .local_cross import load_cross_encoder

            encoder = load_cross_encoder(args)
            if args.schedule and os.getenv("BARNARDIA_TRACE") == "1":
                result = encoder.record(request)
            else:
                result = encoder(request)
        elif args.head:
            backend = LocalBackend(args.head, args.encoder)
            if "schedule" in request or "window_size" in request:
                result = backend(request)
            else:
                from barnardia.rerank.embedding import validate_request

                result = backend.score(*validate_request(request))
        else:
            request.update(request_limits(limits))
            execution = endpoint(args.base_url, args.model, limits.get("max_inflight")).rerank(request)
            result = execution if os.getenv("BARNARDIA_TRACE") == "1" else execution["result"]
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
