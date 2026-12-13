"""Draw the Barnardia flower spike and its horizontal wordmark."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INK = "#0c1028"
VIOLET = "#5628e6"
LAVENDER = "#9e72ff"


def mark(petals: str, bud: str) -> str:
    """Mirror the two tiers across the central gap of a 160-unit square."""
    return f"""<rect x="61" y="13" width="38" height="38" rx="6"
      fill="{bud}" transform="rotate(45 80 32)"/>
<g fill="{petals}">
  <g id="tier">
    <path d="M30 50 Q30 46 34 48 L73 68 Q76 69.5 76 73 V102 Q76 106 72 104
             L33 84 Q30 82.5 30 79 Z"/>
    <path d="M20 97 Q20 93 24 95 L73 119 Q76 120.5 76 124 V152 Q76 156 72 154
             Q47 144 23 131 Q20 129 20 126 Z"/>
  </g>
  <use href="#tier" transform="translate(160 0) scale(-1 1)"/>
</g>"""


def wordmark() -> str:
    """Use custom letter outlines so the wordmark needs no installed font."""
    return """<g fill-rule="evenodd">
  <path d="M0 0 H42 C79 0 81 38 62 47 C87 56 81 100 43 100 H0 Z
           M14 13 V41 H41 C61 41 61 13 41 13 Z
           M14 54 V87 H43 C68 87 68 54 43 54 Z"/>
  <path id="a" d="M88 39 C98 27 108 24 121 24 Q153 24 153 54 V100 H140 V89
                  Q132 102 112 102 C77 102 74 56 114 56 H139 V54
                  C139 34 113 30 98 48 Z M139 67 H115 C93 67 95 90 114 90
                  Q139 90 139 67 Z"/>
  <path id="r" d="M169 26 H183 V38 Q190 22 211 25 V39 Q183 35 183 63 V100 H169 Z"/>
  <path d="M223 26 H237 V37 C250 15 289 20 289 55 V100 H275 V57
           C275 28 237 30 237 59 V100 H223 Z"/>
  <use href="#a" x="213"/>
  <use href="#r" x="213"/>
  <path d="M494 0 H508 V100 H494 V89 C475 115 431 101 431 63
           C431 25 473 11 494 37 Z M445 63 C445 98 495 98 495 63
           C495 28 445 28 445 63 Z"/>
  <circle cx="533" cy="8" r="9"/>
  <path d="M526 26 H540 V100 H526 Z"/>
  <use href="#a" x="464"/>
</g>"""


def svg(width: int, height: int, title: str, drawing: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"
     width="{width}" height="{height}" role="img">
<title>{title}</title>
{drawing}
</svg>
"""


def main() -> None:
    assets = ROOT / "assets"
    docs = ROOT / "docs/assets"
    title = "Barnardia"
    symbol = mark(VIOLET, LAVENDER)
    (assets / "logo.svg").write_text(svg(160, 160, title, symbol))
    (docs / "logo.svg").write_text(svg(160, 160, title, mark("#ffffff", "#c3a6ff")))

    adaptive = "<style>@media (prefers-color-scheme:dark){g{fill:#c3a6ff}rect{fill:white}}</style>"
    (docs / "favicon.svg").write_text(svg(160, 160, title, adaptive + "\n" + symbol))

    lockup = f"""{symbol}
<g fill="{INK}" transform="translate(168 34) scale(.91)">{wordmark()}</g>"""
    dark = "<style>@media (prefers-color-scheme:dark){g{fill:white}}</style>"
    (assets / "wordmark.svg").write_text(svg(736, 160, title, dark + "\n" + lockup))
    preview = f"""<rect width="1280" height="640" fill="white"/>
<g transform="translate(104 166) scale(1.45)">{lockup}</g>
<text x="640" y="475" text-anchor="middle" font-size="40" fill="#484961"
      font-family="Inter, Helvetica, Arial, sans-serif">Listwise reranking and evidence selection</text>"""
    (assets / "social-preview.svg").write_text(svg(1280, 640, title, preview))


if __name__ == "__main__":
    main()
