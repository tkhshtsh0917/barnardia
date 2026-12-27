"""Compare benchmark reports for the same frozen candidate panel."""

import argparse
import codecs
import json
import os
import re
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from tempfile import mkdtemp
from typing import NoReturn

from barnardia.train.features.panels import load_panel, unique_fields

from .artifacts import read_artifact
from .comparison_metrics import compare
from .diagnostics import add_diagnostics
from .headroom import add_headroom
from .judgments import supplement
from .review import manifest, pairs, review_delta
from .truncation import add_truncation


class _ComparisonParser(argparse.ArgumentParser):
    def error(self, message: str, *, prefix: str = "") -> NoReturn:
        _write_stderr(f"{prefix}{self.format_usage()}{self.prog}: error: {message}\n")
        raise SystemExit(2)


def main(argv: list[str] | None = None) -> None:
    """Read validated reports and write a deterministic paired comparison."""
    parser = _ComparisonParser(prog="barnardia bench --kind compare", description=__doc__)
    parser.add_argument("--kind", required=True, choices=("compare",), help=argparse.SUPPRESS)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--baseline-method", help="Score field in a full-score benchmark report")
    parser.add_argument("--candidate-method", help="Score field in a full-score benchmark report")
    parser.add_argument(
        "--baseline-first", type=Path, help="Standalone first-stage score report for a cascade"
    )
    parser.add_argument(
        "--candidate-first", type=Path, help="Standalone first-stage score report for a cascade"
    )
    parser.add_argument(
        "--diagnostics", action="store_true", help="Include first-result changes and unjudged document IDs"
    )
    parser.add_argument(
        "--headroom",
        action="store_true",
        help="Bound possible first-result gains within each returned top list",
    )
    parser.add_argument(
        "--truncation", action="store_true", help="Group first-result changes by input truncation"
    )
    parser.add_argument(
        "--judgments",
        type=Path,
        action="append",
        help="Fill unjudged gains from one cumulative file (requires --headroom)",
    )
    review = parser.add_mutually_exclusive_group()
    review.add_argument(
        "--review-only", action="store_true", help="Emit blind changed pairs including panel text"
    )
    review.add_argument("--review-labels", type=Path, help="Read paired Y/P/N/U labels for changed results")
    parser.add_argument("--cutoff", type=int, default=10)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New JSON file. Defaults to stdout.")
    parser.add_argument("panel", type=Path)
    args = parser.parse_args(argv)

    if args.judgments is not None:
        if len(args.judgments) != 1:
            parser.error("supply --judgments only once with all cumulative judgments")
        args.judgments = args.judgments[0]

    if args.cutoff < 1 or args.samples < 100:
        parser.error("use a positive cutoff and at least 100 bootstrap samples")

    # Encode warnings and any subsequent error together so stderr has a single BOM.
    warnings: list[str] = []
    try:
        payload = render(args)
        if args.output is None:
            _write_stdout(payload)
        else:
            _publish(args.output, payload, private=args.review_only, warn=warnings.append)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error), prefix="".join(warnings))

    if warnings:
        _write_stderr("".join(warnings))


def _write_stdout(payload: str) -> None:
    stream = sys.stdout
    if stream is None:
        raise ValueError("stdout is unavailable, use --output")

    # Reject lone surrogates even on streams configured to pass them through.
    payload.encode("utf-8")
    payload += "\n"

    encoding = getattr(stream, "encoding", None) or "utf-8"
    if codecs.lookup(encoding).name not in ("utf-8", "utf-8-sig"):
        # Only JSON strings can contain non-ASCII text. Escape it before a lossy
        # stream can change an ID, preserving existing JSON escapes verbatim.
        payload = re.sub(r"[^\x00-\x7f]+", lambda match: json.dumps(match[0])[1:-1], payload)

        if not _round_trips(payload, encoding):
            raise ValueError(f"stdout encoding {encoding} cannot preserve the report, use --output")

    stream.write(payload)


def _round_trips(payload: str, encoding: str) -> bool:
    # Model a single stream write. Some encoders buffer text until a later
    # write or cannot represent every printable ASCII character.
    try:
        encoder = codecs.getincrementalencoder(encoding)()
        return encoder.encode(payload, final=False).decode(encoding) == payload
    except UnicodeError:
        return False


def _write_stderr(message: str) -> None:
    stream = sys.stderr
    if stream is None:
        return

    with suppress(OSError, ValueError):
        try:
            fd = stream.fileno()
        except (AttributeError, OSError):
            stream.write(message)
        else:
            # A buffered write to a broken pipe can fail again at interpreter shutdown.
            encoding = getattr(stream, "encoding", None) or "utf-8"
            os.write(fd, message.encode(encoding, errors="backslashreplace"))


def _publish(
    output: Path, payload: str, *, private: bool = False, warn: Callable[[str], None] = _write_stderr
) -> None:
    """Publish a complete UTF-8 report without replacing a concurrent writer's file."""
    data = (payload + "\n").encode("utf-8")
    # Resolve symlinks before tempfile normalizes parent traversals.
    parent = Path(os.path.realpath(output.parent, strict=True))

    directory = Path(mkdtemp(dir=parent))
    staged = directory / "comparison.json"
    try:
        if private:
            with open(staged, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                stream.write(data)
        else:
            staged.write_bytes(data)
        output.hardlink_to(staged)
    finally:
        # Recursive cleanup may chmod the inode shared with the published report.
        try:
            staged.unlink(missing_ok=True)
            directory.rmdir()
        except OSError as error:
            warn(f"warning: could not remove {directory}: {error}\n")


def render(args: argparse.Namespace) -> str:
    panel, digest = load_panel(args.panel)
    baseline = read_artifact(
        args.baseline, panel, digest, args.cutoff, args.baseline_method, args.baseline_first
    )
    candidate = read_artifact(
        args.candidate, panel, digest, args.cutoff, args.candidate_method, args.candidate_first
    )

    headroom = getattr(args, "headroom", False)
    review_only = getattr(args, "review_only", False)
    labels = getattr(args, "review_labels", None)
    judgments = getattr(args, "judgments", None)
    if judgments is not None:
        if not headroom or review_only or labels is not None:
            raise ValueError("--judgments requires --headroom and cannot be combined with paired review")
        panel, provenance = supplement(judgments, panel, digest)

    if review_only or labels is not None:
        if labels is None:
            return json.dumps(manifest(pairs(panel, baseline, candidate)), ensure_ascii=False)
        records = json.loads(labels.read_bytes(), object_pairs_hook=unique_fields)
        if not isinstance(records, list):
            raise ValueError("expected a list of review labels")
        changes = pairs(panel, baseline, candidate, records=records)

    report = compare(panel, baseline, candidate, args.cutoff, args.samples, args.seed)
    if labels is not None:
        report["review"] = review_delta(changes, records, len(panel), args.samples, args.seed)
    if getattr(args, "diagnostics", False):
        add_diagnostics(report, panel, baseline, candidate)
    if headroom:
        add_headroom(report, panel, baseline, candidate, include_ids=judgments is not None)
    if judgments is not None:
        report["judgments"] = provenance
    if getattr(args, "truncation", False):
        add_truncation(report, panel, baseline, candidate)

    return json.dumps({"panel_sha256": digest, **report}, ensure_ascii=False, allow_nan=False)
