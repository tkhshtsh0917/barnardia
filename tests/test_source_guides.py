"""Run in both the checkout and the unpacked source distribution."""

import re
import shlex
import tomllib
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
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    release = f"barnardia-{version}"
    assert f"With Barnardia {version} installed" in guide
    assert f"with Barnardia {version} and the base installation" in guide
    assert f"https://pypi.org/project/barnardia/{version}/#files" in guide

    archives = [shlex.split(line) for line in guide.splitlines() if line.startswith("tar -xzf barnardia-")]
    recipes = [
        ("external_rankings.py", "benchmark_table.py"),
        ("external_rankings.py", "evidence_compare.py", "evidence.json"),
    ]
    for command, files in zip(archives, recipes, strict=True):
        assert command[:3] == ["tar", "-xzf", f"{release}.tar.gz"]
        assert command[3:] == [f"{release}/examples/{name}" for name in files]
        for name in files:
            assert (root / "examples" / name).is_file()
            if name.endswith(".py"):
                assert f"/blob/v{version}/examples/{name}" in guide
    assert guide.splitlines().count(f"cd {release}/examples") == len(recipes)
