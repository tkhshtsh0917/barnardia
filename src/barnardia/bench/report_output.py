"""Lossless JSON output for saved benchmark comparisons."""

import codecs
import json
import re
import sys


def write_json_stdout(payload: str, *, hint: str) -> None:
    """Reject encodings that would change the report before writing any bytes."""
    stream = sys.stdout
    if stream is None:
        raise ValueError(f"stdout is unavailable, {hint}")

    # Reject lone surrogates even on streams configured to pass them through.
    payload.encode("utf-8")
    payload += "\n"

    encoding = getattr(stream, "encoding", None) or "utf-8"
    if codecs.lookup(encoding).name not in ("utf-8", "utf-8-sig"):
        # Only JSON strings can contain non-ASCII text. Escape it before a lossy
        # stream can change an ID, preserving existing JSON escapes verbatim.
        payload = re.sub(r"[^\x00-\x7f]+", lambda match: json.dumps(match[0])[1:-1], payload)

        if not _round_trips(payload, encoding):
            raise ValueError(f"stdout encoding {encoding} cannot preserve the report, {hint}")

    stream.write(payload)


def _round_trips(payload: str, encoding: str) -> bool:
    # Model a single stream write. Some encoders buffer text until a later
    # write or cannot represent every printable ASCII character.
    try:
        encoder = codecs.getincrementalencoder(encoding)()
        return encoder.encode(payload, final=False).decode(encoding) == payload
    except UnicodeError:
        return False
