"""Build a release wheel with portable compiler source locations."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __package__:
    from .build_paths import has_build_path
    from .runtime_notices import collect_notices, command, stage_notices
else:
    from build_paths import has_build_path
    from runtime_notices import collect_notices, command, stage_notices


def remap_flags(source: Path, environment: dict[str, str]) -> list[str]:
    roots = {
        source: "/barnardia",
        Path(environment.get("CARGO_HOME", Path.home() / ".cargo")): "/cargo",
        Path(environment.get("RUSTUP_HOME", Path.home() / ".rustup")): "/rustup",
    }
    mappings = {}
    for root, replacement in roots.items():
        for spelling in (root.absolute(), root.resolve()):
            mappings[str(spelling)] = replacement
    return [f"--remap-path-prefix={root}={replacement}" for root, replacement in mappings.items()]


def build_wheel(
    source: Path,
    maturin: Path | str,
    interpreter: Path | str,
    output: Path,
    *,
    compatibility: str | None = None,
) -> Path:
    environment = os.environ.copy()
    encoded = environment.get("CARGO_ENCODED_RUSTFLAGS")
    flags = encoded.split("\x1f") if encoded else shlex.split(environment.get("RUSTFLAGS", ""))
    environment["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags + remap_flags(source, environment))

    source = source.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("barnardia-*.whl")):
        raise ValueError("output already contains a runtime wheel")

    version = command(source, "rustc", "-vV")
    target = next(line.split(": ", 1)[1] for line in version.splitlines() if line.startswith("host: "))
    rust_doc = Path(command(source, "rustc", "--print", "sysroot")) / "share/doc/rust"
    expression, notices = collect_notices(source, target, rust_doc)

    platform_args = ["--compatibility", compatibility, "--auditwheel", "check"] if compatibility else []
    with TemporaryDirectory(dir=output) as directory, stage_notices(source, expression, notices):
        staging = Path(directory)
        subprocess.run(
            [
                maturin,
                "build",
                "--locked",
                "--release",
                "--strip",
                "--target",
                target,
                "--interpreter",
                interpreter,
                "--out",
                staging,
                *platform_args,
            ],
            check=True,
            cwd=source,
            env=environment,
        )

        (wheel,) = staging.glob("barnardia-*.whl")
        validate_wheel(wheel, notices)
        return wheel.rename(output / wheel.name)


def validate_wheel(wheel: Path, notices: dict[str, bytes]) -> None:
    """Reject unsafe build output before exposing it to installers."""
    with ZipFile(wheel) as archive:
        for member_info in archive.infolist():
            if has_build_path(archive.read(member_info)):
                raise ValueError("local build path in wheel; check Rust toolchain and stripping")

        for name, content in notices.items():
            (member,) = [
                entry for entry in archive.namelist() if entry.endswith(f".dist-info/licenses/{name}")
            ]
            if archive.read(member) != content:
                raise ValueError(f"packaged license differs from the build input: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maturin", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--interpreter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compatibility", help="Require a platform tag, such as manylinux_2_35")
    args = parser.parse_args()

    build_wheel(args.source, args.maturin, args.interpreter, args.out, compatibility=args.compatibility)


if __name__ == "__main__":
    main()
