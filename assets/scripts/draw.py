"""Draw the Barnardia mark and repository preview as editable SVG files."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def mark(ink: str) -> str:
    petals = "".join(
        f'<ellipse cy="-15" rx="8.5" ry="14.5" transform="rotate({rotation})"/>'
        for rotation in range(0, 360, 60)
    )

    return (
        '<defs><mask id="flower-cutout" x="-36" y="-36" width="72" height="72" maskUnits="userSpaceOnUse">'
        '<rect x="-36" y="-36" width="72" height="72" fill="white"/><circle r="6.2" fill="black"/>'
        "</mask></defs>"
        f'<g fill="{ink}" transform="translate(80 47)" mask="url(#flower-cutout)">{petals}</g>'
        f'<path d="M80 136V73M80 107L103 87H124M80 116L57 97H36" fill="none" '
        f'stroke="{ink}" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def logo(ink: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160" role="img">'
        "<title>Barnardia flower and ranked branches</title>"
        f"{mark(ink)}</svg>\n"
    )


def social() -> str:
    flower = mark("#ddc5ff")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640" width="1280" height="640" role="img">
<title>Barnardia — Listwise reranking and evidence selection</title>
<defs>
  <linearGradient id="background" x2="1" y2="1" gradientUnits="objectBoundingBox">
    <stop stop-color="#141e31"/><stop offset="1" stop-color="#2c2446"/>
  </linearGradient>
  <radialGradient id="bloom">
    <stop stop-color="#7c52a0" stop-opacity=".46"/><stop offset="1" stop-color="#7c52a0" stop-opacity="0"/>
  </radialGradient>
</defs>
<rect width="1280" height="640" fill="url(#background)"/>
<circle cx="1065" cy="229" r="395" fill="url(#bloom)"/>
<rect x="38" y="38" width="1204" height="564" rx="28" fill="none" stroke="#d7c8ef" stroke-opacity=".22"/>
<g font-family="Inter, Helvetica, Arial, sans-serif">
  <text x="94" y="281" fill="#fff" font-size="96" font-weight="700">Barnardia</text>
  <text x="99" y="358" fill="#e4d9f5" font-size="35">Listwise reranking</text>
  <text x="99" y="407" fill="#e4d9f5" font-size="35">&amp; evidence selection</text>
</g>
<g transform="translate(802 113) scale(2.65)">{flower}</g>
</svg>
"""


def main() -> None:
    colored = logo("#6744a1")
    (ROOT / "assets/logo.svg").write_text(colored, encoding="utf-8")
    (ROOT / "docs/assets/favicon.svg").write_text(colored, encoding="utf-8")
    (ROOT / "docs/assets/logo.svg").write_text(logo("#e7d4ff"), encoding="utf-8")
    (ROOT / "assets/social-preview.svg").write_text(social(), encoding="utf-8")


if __name__ == "__main__":
    main()
