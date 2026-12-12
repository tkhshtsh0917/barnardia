"""Check local links in the complete GitHub Pages output."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

SITE = "https://tkhshtsh0917.github.io/barnardia/"


class AssetLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"a", "img", "link", "script"}:
            self.links.extend(value for key, value in attrs if key in {"href", "src"} and value)


def local_targets(site: Path, page: Path) -> list[Path]:
    parser = AssetLinks()
    parser.feed(page.read_text(encoding="utf-8"))

    base = urljoin(SITE, page.relative_to(site).as_posix())
    targets = []
    for link in parser.links:
        url = urljoin(base, link)
        if url.startswith(SITE):
            relative = unquote(urlsplit(url).path).removeprefix("/barnardia/")
            target = site / relative
            targets.append(target / "index.html" if target.is_dir() else target)

    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, nargs="?", default=Path("site"))
    args = parser.parse_args()
    site = args.site.resolve()

    pages = list(site.rglob("*.html"))
    if not pages:
        parser.error(f"no HTML pages under {site}")

    missing = [
        (page.relative_to(site), target.relative_to(site))
        for page in pages
        for target in local_targets(site, page)
        if not target.is_file()
    ]
    if missing:
        for page, target in missing:
            print(f"{page}: missing {target}")
        raise SystemExit(1)

    print(f"Local links checked across {len(pages)} HTML pages.")


if __name__ == "__main__":
    main()
