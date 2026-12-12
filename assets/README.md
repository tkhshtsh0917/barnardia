# Barnardia assets

The mark pairs a six-petaled Barnardia flower with stepped branches that suggest ranking. It has one ink color and works without the wordmark.
The source and exported graphics are distributed under Apache-2.0.

| File | Use |
| --- | --- |
| `logo.svg`, `logo.png` | Editable mark and 512 × 512 export |
| `social-preview.svg`, `social-preview.png` | 1280 × 640 preview for the repository and README |
| `../docs/assets/logo.svg`, `../docs/assets/favicon.svg` | Documentation header and browser icon |

Regenerate the vectors with `python assets/scripts/draw.py`. To export PNGs,
install `@resvg/resvg-js@2.6.2` in a temporary npm prefix and run
`NODE_PATH=/path/to/prefix/node_modules node assets/scripts/render.cjs`.
The preview uses Inter with Helvetica and Arial fallbacks. Review the raster
output and add the new reviewed PNG hashes in the public-history check when
changing the assets.
