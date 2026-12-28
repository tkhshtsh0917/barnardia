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
