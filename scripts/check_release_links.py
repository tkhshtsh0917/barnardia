"""Check the published commands guide and its versioned example links after release."""

import argparse
import tomllib
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

if __package__:
    from .check_docs import SITE, AssetLinks
else:
    from check_docs import SITE, AssetLinks

GUIDE = SITE + "commands/"
REPOSITORY = "https://github.com/tkhshtsh0917/barnardia"


def download(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def check(version: str, fetch: Callable[[str], str]) -> None:
    """Require the expected targets in Pages before fetching those exact URLs."""
    page = AssetLinks()
    page.feed(fetch(GUIDE))
    files = f"https://pypi.org/project/barnardia/{version}/#files"
    examples = ("external_rankings.py", "benchmark_table.py", "evidence_compare.py")
    scripts = [f"{REPOSITORY}/blob/v{version}/examples/{name}" for name in examples]

    for target in [files, *scripts]:
        if target not in page.links:
            raise ValueError(f"missing link in {GUIDE}: {target}")

    if f"barnardia-{version}.tar.gz" not in fetch(files):
        raise ValueError(f"missing source distribution at {files}")
    for url, name in zip(scripts, examples, strict=True):
        if name not in fetch(url):
            raise ValueError(f"expected example name missing at {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    version = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]

    try:
        check(version, download)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Verified the published guide, source distribution link and three example links for {version}.")


if __name__ == "__main__":
    main()
