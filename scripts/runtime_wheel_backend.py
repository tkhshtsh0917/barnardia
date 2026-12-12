"""PEP 517 wheel entry point shipped in the runtime source distribution."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from .build_runtime_wheel import build_wheel as build_release_wheel


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, str | list[str]] | None = None,
    metadata_directory: str | None = None,
) -> str:
    if config_settings:
        raise ValueError("the runtime sdist uses the locked release build without config settings")

    maturin = shutil.which("maturin")
    if maturin is None:
        raise RuntimeError("maturin is required to build the runtime sdist")

    return build_release_wheel(
        Path(__file__).resolve().parents[1], maturin, sys.executable, Path(wheel_directory)
    ).name
