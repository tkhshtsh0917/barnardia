"""Check the published commands guide and its versioned example links after release."""

import argparse
import tomllib
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

if __package__:
    from .check_docs import SITE, AssetLinks
else:
    from check_docs import SITE, AssetLinks

ROOT = Path(__file__).resolve().parents[1]
GUIDE = SITE + "commands/"
REPOSITORY = "https://github.com/tkhshtsh0917/barnardia"
RAW = "https://raw.githubusercontent.com/tkhshtsh0917/barnardia"
EXAMPLES = ("external_rankings.py", "benchmark_table.py", "evidence_compare.py")


def download(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def links(html: str) -> list[str]:
    page = AssetLinks()
    page.feed(html)
    return page.links


def has_sdist(html: str, version: str) -> bool:
    filename = f"barnardia-{version}.tar.gz"
    for link in links(html):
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
    targets = links(fetch(GUIDE))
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
        if name not in fetch(url) or contents != expected:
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
