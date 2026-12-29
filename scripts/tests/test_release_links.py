"""Check release verification offline, including stale Pages and missing files."""

import pytest

from scripts.check_release_links import GUIDE, REPOSITORY, check


@pytest.fixture
def pages() -> dict[str, str]:
    targets = {"https://pypi.org/project/barnardia/1.2.3/#files": "barnardia-1.2.3.tar.gz"}
    for name in ("external_rankings.py", "benchmark_table.py", "evidence_compare.py"):
        targets[f"{REPOSITORY}/blob/v1.2.3/examples/{name}"] = name

    targets[GUIDE] = "".join(f'<a href="{url}">download</a>' for url in targets)
    return targets


def test_release_links(pages: dict[str, str]) -> None:
    check("1.2.3", pages.__getitem__)


def test_stale_guide(pages: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="missing link"):
        check("1.2.4", pages.__getitem__)


@pytest.mark.parametrize("suffix", ["#files", "evidence_compare.py"])
def test_missing_release_content(pages: dict[str, str], suffix: str) -> None:
    target = next(url for url in pages if url.endswith(suffix))
    pages[target] = "No such file"

    with pytest.raises(ValueError, match="missing"):
        check("1.2.3", pages.__getitem__)
