"""Build the public guide site and its source-generated Python and Rust APIs."""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def render_rust(target: Path) -> Path:
    """Generate only the two public crates, without including workspace build files."""
    subprocess.run(
        [
            "cargo",
            "doc",
            "--locked",
            "--no-deps",
            "--lib",
            "-p",
            "barnardia-core",
            "-p",
            "barnardia-runtime",
            "--target-dir",
            target,
            "--config",
            'build.rustdocflags=["-D", "warnings"]',
        ],
        cwd=ROOT,
        check=True,
    )

    docs = target / "doc"

    # rustdoc inlines docs from tracing's blanket impl with an unresolved
    # relative link when dependencies are excluded. Point it to its upstream page.
    inherited_link = 'href="dispatcher#setting-the-default-subscriber"'
    tracing_link = (
        'href="https://docs.rs/tracing/latest/tracing/dispatcher/index.html#setting-the-default-subscriber"'
    )
    for page in (docs / "barnardia_runtime").rglob("*.html"):
        source = page.read_text(encoding="utf-8")
        if inherited_link in source:
            page.write_text(source.replace(inherited_link, tracing_link), encoding="utf-8")

    return docs


def build_site(output: Path) -> None:
    """Build Zensical and add rustdoc without processing its assets as Markdown."""
    if output.exists():
        raise FileExistsError(f"documentation output already exists: {output}")

    with TemporaryDirectory(prefix="barnardia-docs-") as directory:
        work = Path(directory)
        guides = work / "docs"
        staging = work / "site"

        shutil.copytree(ROOT / "docs", guides)
        for image in ("wordmark.svg", "social-preview.png"):
            shutil.copy2(ROOT / "assets" / image, guides / "assets")

        # The source archive keeps the wordmark at the project root.
        index = guides / "index.md"
        source = index.read_text(encoding="utf-8")
        index.write_text(
            source.replace("(../assets/wordmark.svg)", "(assets/wordmark.svg)"), encoding="utf-8"
        )

        shutil.copytree(ROOT / "overrides", work / "overrides")
        shutil.copy2(ROOT / "zensical.toml", work)
        python_source = Path("src/barnardia")
        shutil.copytree(
            ROOT / python_source,
            work / python_source,
            ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyd"),
        )
        rust = render_rust(work / "target")
        reference = Path("reference/rust-api")

        subprocess.run([sys.executable, "-m", "zensical", "build"], cwd=work, check=True)
        shutil.copytree(rust, staging / reference, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".lock"))
        shutil.copytree(staging, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "site")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    build_site(args.output.resolve())


if __name__ == "__main__":
    main()
