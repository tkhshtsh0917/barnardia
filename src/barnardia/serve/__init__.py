"""Serve reranking over REST, gRPC or MCP stdio."""

import argparse
from importlib import import_module

from barnardia.rerank.backend import (
    LocalBackend,
    add_backend_options,
    endpoint,
    schedule_options,
    validate_cross_options,
)
from barnardia.rerank.limits import endpoint_limits, request_limits


def main(argv):
    parser = argparse.ArgumentParser(prog="barnardia serve", description=__doc__)
    parser.add_argument("protocol", nargs="?", choices=("http", "grpc", "mcp"), default="http")
    parser.add_argument("--host", help="Listening address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, help="Listening port (HTTP 8000, gRPC 50051)")
    add_backend_options(parser)
    args = parser.parse_args(argv)
    validate_cross_options(parser, args)
    limits = endpoint_limits(parser, args)

    if args.protocol == "mcp" and (args.host is not None or args.port is not None):
        parser.error("MCP uses stdio")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.encoder and not args.head or args.base_url and args.head:
        parser.error("--encoder requires --head, which cannot be combined with --base-url")

    transport = import_module(f".{args.protocol}", __package__)
    try:
        options = {} if args.cross_encoder else schedule_options(args)
        if args.cross_encoder:
            from barnardia.rerank.local_cross import load_cross_encoder

            backend = load_cross_encoder(args)
        elif args.head:
            backend = LocalBackend(args.head, args.encoder)
        else:
            options.update(request_limits(limits))
            client = endpoint(args.base_url, args.model, limits.get("max_inflight"))

            def backend(request):
                return client.rerank(request)["result"]

        service = RankingService(backend, options)
        transport.serve(
            service, args.host or "127.0.0.1", args.port or (50051 if args.protocol == "grpc" else 8000)
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


class RankingService:
    def __init__(self, backend, options):
        self.backend = backend
        self.options = options

    def __call__(self, request):
        if not isinstance(request, dict) or request.keys() - {"query", "candidates", "top_k"}:
            raise ValueError("expected query, candidates and optional top_k")
        query, candidates = request.get("query"), request.get("candidates")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 1000:
            raise ValueError("supply between 1 and 1000 candidates")
        ids = set()
        for doc in candidates:
            if not isinstance(doc, dict) or not all(
                isinstance(doc.get(k), str) and doc[k].strip() for k in ("id", "text")
            ):
                raise ValueError("each candidate needs a nonempty id and text")
            if doc["id"] in ids:
                raise ValueError("candidate IDs must be unique")
            ids.add(doc["id"])

        k = request.get("top_k", min(10, len(candidates)))
        if type(k) is not int or not 1 <= k <= len(candidates):
            raise ValueError("top_k must be a positive integer within the candidate count")
        return self.backend({**request, **self.options, "top_k": k})
