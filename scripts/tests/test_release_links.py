"""Exercise the post-release checks offline, including stale pages and missing files."""

import pytest

from scripts.check_release_links import EXAMPLES, GUIDE, RAW, REPOSITORY, ROOT, check

FILES = "https://pypi.org/project/barnardia/1.2.3/#files"


@pytest.fixture
def pages() -> dict[str, str]:
    targets = {
        FILES: '<a href="https://files.pythonhosted.org/packages/a/barnardia-1.2.3.tar.gz#sha256=abc">sdist</a>'
    }
    for name in EXAMPLES:
        targets[f"{REPOSITORY}/blob/v1.2.3/examples/{name}"] = (
            f"<title>barnardia/examples/{name} at v1.2.3 · tkhshtsh0917/barnardia · GitHub</title>"
        )

    targets[GUIDE] = "".join(f'<a href="{url}">download</a>' for url in targets)
    for name in EXAMPLES:
        targets[f"{RAW}/v1.2.3/examples/{name}"] = (ROOT / "examples" / name).read_text(encoding="utf-8")
    return targets


def test_release_links(pages: dict[str, str]) -> None:
    check("1.2.3", pages.__getitem__)


def test_stale_guide(pages: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="missing link"):
        check("1.2.4", pages.__getitem__)


@pytest.mark.parametrize(
    "body",
    [
        '<img src="https://files.pythonhosted.org/packages/a/barnardia-1.2.3.tar.gz">',
        "Missing barnardia-1.2.3.tar.gz",
        '<a href="https://files.pythonhosted.org/barnardia-1.2.2.tar.gz">old</a>',
        '<a href="https://example.org/barnardia-1.2.3.tar.gz">wrong host</a>',
    ],
)
def test_missing_release_archive(pages: dict[str, str], body: str) -> None:
    pages[FILES] = body
    with pytest.raises(ValueError, match="missing source distribution"):
        check("1.2.3", pages.__getitem__)


@pytest.mark.parametrize("target", [f"{RAW}/v1.2.3", f"{REPOSITORY}/blob/v1.2.3"])
def test_missing_tagged_example(pages: dict[str, str], target: str) -> None:
    pages[f"{target}/examples/evidence_compare.py"] = "No such file"
    with pytest.raises(ValueError, match="mismatched example"):
        check("1.2.3", pages.__getitem__)


@pytest.mark.parametrize("target", [f"{RAW}/v1.2.3", f"{REPOSITORY}/blob/v1.2.3"])
def test_filename_in_error_body_does_not_prove_publication(pages: dict[str, str], target: str) -> None:
    pages[f"{target}/examples/evidence_compare.py"] = "Missing evidence_compare.py"

    with pytest.raises(ValueError, match="mismatched example"):
        check("1.2.3", pages.__getitem__)


def test_wrong_tag_in_browser_title(pages: dict[str, str]) -> None:
    url = f"{REPOSITORY}/blob/v1.2.3/examples/evidence_compare.py"
    pages[url] = pages[url].replace("v1.2.3", "v1.2.2")
    with pytest.raises(ValueError, match="mismatched example"):
        check("1.2.3", pages.__getitem__)
