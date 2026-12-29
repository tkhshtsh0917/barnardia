"""Check the published commands guide and its versioned example links after release."""

import argparse
import tomllib
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

if __package__:
    from .check_docs import SITE
else:
    from check_docs import SITE

ROOT = Path(__file__).resolve().parents[1]
GUIDE = SITE + "commands/"
REPOSITORY = "https://github.com/tkhshtsh0917/barnardia"
RAW = "https://raw.githubusercontent.com/tkhshtsh0917/barnardia"
EXAMPLES = ("external_rankings.py", "benchmark_table.py", "evidence_compare.py")


def download(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


class Page(HTMLParser):
    """Collect clickable links and the browser title separately from other text and assets."""

    def __init__(self, html: str):
        super().__init__()
        self.links: list[str] = []
        self.title = ""
        self.in_title = False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a" and (href := dict(attrs).get("href")):
            self.links.append(href)
        if tag == "title":
            self.in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title += data


def has_sdist(html: str, version: str) -> bool:
    filename = f"barnardia-{version}.tar.gz"
    for link in Page(html).links:
        url = urlsplit(link)
        if (
            url.scheme == "https"
            and url.netloc == "files.pythonhosted.org"
            and url.path.endswith("/" + filename)
        ):
            return True
    return False


def check(version: str, fetch: Callable[[str], str]) -> None:
    """Verify the guide targets, PyPI file link and contents of the tagged examples."""
    targets = Page(fetch(GUIDE)).links
    files = f"https://pypi.org/project/barnardia/{version}/#files"
    scripts = [f"{REPOSITORY}/blob/v{version}/examples/{name}" for name in EXAMPLES]

    for target in [files, *scripts]:
        if target not in targets:
            raise ValueError(f"missing link in {GUIDE}: {target}")

    if not has_sdist(fetch(files), version):
        raise ValueError(f"missing source distribution at {files}")

    for url, name in zip(scripts, EXAMPLES, strict=True):
        contents = fetch(f"{RAW}/v{version}/examples/{name}")
        expected = (ROOT / "examples" / name).read_text(encoding="utf-8")
        title = Page(fetch(url)).title
        expected_title = f"barnardia/examples/{name} at v{version} · tkhshtsh0917/barnardia"
        if expected_title not in title or contents != expected:
            raise ValueError(f"missing or mismatched example at {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

    try:
        check(version, download)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Verified the published guide, source distribution link and three tagged examples for {version}.")


if __name__ == "__main__":
    main()
