"""Check the identity of files used by local Transformers encoder snapshots."""

from __future__ import annotations

from hashlib import file_digest, sha256
from pathlib import Path

ENCODER_FILES = {".json", ".model", ".safetensors", ".tiktoken", ".txt", ".vocab", ".bpe"}


def snapshot_digest(path: str | Path) -> str:
    """Hash model and tokenizer files by relative name and content, ignoring sidecar docs."""
    root = Path(path)
    files = sorted(
        file
        for file in root.iterdir()
        if file.is_file()
        and (file.suffix in ENCODER_FILES or file.match("pytorch_model*.bin"))
        and file.name != "LICENSE.txt"
    )
    if not (root / "config.json").is_file() or not files:
        raise ValueError("expected a local Transformers snapshot with config.json")

    digest = sha256()
    for file in files:
        digest.update(file.name.encode("utf-8") + b"\0")
        with file.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())

    return digest.hexdigest()


def verify_snapshot(path: str | Path, expected: str | None) -> None:
    """Reject a different model or tokenizer when the input records its digest."""
    if expected is not None and snapshot_digest(path) != expected:
        raise ValueError("encoder snapshot files do not match the trained head")
