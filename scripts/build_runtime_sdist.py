"""Build the runtime sdist with platform-dependent license metadata."""

from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

DYNAMIC_LICENSE_FIELDS = ("License-Expression", "License-File")
BACKEND_FILES = ("build_paths.py", "runtime_wheel_backend.py", "build_runtime_wheel.py", "runtime_notices.py")
BACKEND_PACKAGE = "_barnardia_build"


def with_wheel_backend(contents: bytes) -> bytes:
    original = b'build-backend = "maturin"'

    if contents.count(original) != 1:
        raise ValueError("unexpected runtime sdist build backend")

    return contents.replace(
        original,
        f'build-backend = "{BACKEND_PACKAGE}.runtime_wheel_backend"\nbackend-path = ["."]'.encode(),
    )


def prepare_archive(source: Path, target: Path) -> None:
    with tarfile.open(source, "r:gz") as original, tarfile.open(target, "w:gz") as result:
        changed = False
        root = None
        has_backend_config = False

        for entry in original:
            stream = original.extractfile(entry) if entry.isfile() else None
            path = Path(entry.name)
            if entry.isfile() and len(path.parts) == 2 and path.name == "PKG-INFO":
                content = stream.read()
                headers, separator, body = content.partition(b"\n\n")
                if changed or not headers.startswith(b"Metadata-Version: 2.4\n"):
                    raise ValueError("unexpected runtime sdist core metadata")
                fields = b"".join(f"\nDynamic: {name}".encode() for name in DYNAMIC_LICENSE_FIELDS)
                payload = headers.rstrip(b"\n") + fields + separator + body
                if not separator:
                    payload += b"\n"
                entry.size = len(payload)
                stream = io.BytesIO(payload)
                root = path.parts[0]
                changed = True
            if entry.isfile() and len(path.parts) == 2 and path.name == "pyproject.toml":
                payload = with_wheel_backend(stream.read())
                entry.size = len(payload)
                stream = io.BytesIO(payload)
                has_backend_config = True
            result.addfile(entry, stream)

        if not changed:
            raise ValueError("runtime sdist is missing its root PKG-INFO")
        if not has_backend_config:
            raise ValueError("runtime sdist is missing its root pyproject.toml")

        for filename in ("__init__.py", *BACKEND_FILES):
            content = b"" if filename == "__init__.py" else Path(__file__).with_name(filename).read_bytes()
            entry = tarfile.TarInfo(f"{root}/{BACKEND_PACKAGE}/{filename}")
            entry.mode = 0o644
            entry.size = len(content)
            result.addfile(entry, io.BytesIO(content))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maturin", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        subprocess.run(
            [
                args.maturin,
                "sdist",
                "--out",
                staging,
            ],
            check=True,
            cwd=args.source.resolve(),
        )

        (original,) = staging.glob("barnardia-*.tar.gz")
        updated = staging / "staged.tar.gz"
        prepare_archive(original, updated)
        updated.replace(output / original.name)


if __name__ == "__main__":
    main()
