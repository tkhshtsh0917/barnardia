"""Train, benchmark, serve, and run rerankers."""

import argparse
import sys
from importlib import import_module
from importlib.metadata import version

from ._rust import run_json

COMMANDS = {
    "rerank": ".rerank",
    "serve": ".serve",
    "train": ".train.cli",
    "bench": ".bench",
    "prepare": ".train.features.prepare",
    "evaluate": ".bench.models",
}


def invoke_runtime(command: str, parser: argparse.ArgumentParser) -> None:
    try:
        result = run_json(command, sys.stdin.read())
    except ValueError as error:
        parser.exit(1, f"{error}\n")

    print(result)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="barnardia", description=__doc__)
    parser.add_argument("--version", action="version", version=version("barnardia"))
    parser.add_argument("command", choices=(*COMMANDS, "fake", "replay", "select"))
    argv = sys.argv[1:] if argv is None else argv
    command = parser.parse_args(argv[:1]).command

    if command not in COMMANDS:
        subcommand = argparse.ArgumentParser(prog=f"barnardia {command}")
        subcommand.parse_args(argv[1:])
        invoke_runtime(command, subcommand)
        return

    try:
        import_module(COMMANDS[command], __package__).main(argv[1:])
    except ModuleNotFoundError as error:
        extras = {
            "torch": "training",
            "pyarrow": "training",
            "transformers": "training",
            "grpc": "grpc",
            "google.protobuf": "grpc",
            "mcp": "mcp",
        }
        if error.name not in extras:
            raise
        sys.exit(f"Install the {extras[error.name]!r} extra for this command.")
