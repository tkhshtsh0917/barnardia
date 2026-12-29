"""Run in both the checkout and the unpacked source distribution."""

import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest


@pytest.mark.parametrize("guide", ["index.md", "reference/rust.md"])
def test_source_guide_targets_are_available(guide: str) -> None:
    root = Path(__file__).resolve().parents[1]
    page = root / "docs" / guide
    links = re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8"))
    assert links

    for link in links:
        target = urlsplit(link)
        if not target.scheme and target.path:
            path = (page.parent / target.path).resolve()
            assert path.is_relative_to(root)
            assert path.is_file(), link

    if guide == "reference/rust.md":
        for crate in ("barnardia_core", "barnardia_runtime"):
            assert f"https://tkhshtsh0917.github.io/barnardia/reference/rust-api/{crate}/index.html" in links


def test_comparison_examples_match_documented_source_archive() -> None:
    root = Path(__file__).resolve().parents[1]
    guide = (root / "docs" / "commands.md").read_text(encoding="utf-8")
    version = re.search(r"tar -xzf barnardia-([0-9.]+)\.tar\.gz", guide)
    assert version
    release = f"barnardia-{version[1]}"
    assert f"With Barnardia {version[1]} installed" in guide
    assert f"with Barnardia {version[1]} and the base installation" in guide
    assert f"https://pypi.org/project/barnardia/{version[1]}/#files" in guide

    for script in ("external_rankings.py", "benchmark_table.py", "evidence_compare.py"):
        path = f"examples/{script}"
        assert (root / path).is_file()
        assert f"/blob/v{version[1]}/{path}" in guide
        assert f"{release}/{path}" in guide
    assert f"cd {release}/examples" in guide
