#!/usr/bin/env python3
"""Make the typefaces the figures embed, and the widths `figures.py` lays text out by.

    uv run --with fonttools --with brotli scripts/figure_fonts.py <Instrument Sans> <its italic> <IBM Plex Mono Regular>

The three arguments are the .ttf files as Google Fonts ships them: the two variable
files of Instrument Sans and the regular weight of IBM Plex Mono. It writes, under
docs/assets/fonts:

    sans.woff2          Instrument Sans at normal width, weights 400 to 600
    sans-italic.woff2   its italic at weight 400
    mono.woff2          IBM Plex Mono Regular, renamed: "Plex" is a reserved font name
    metrics.json        the advance of every character, per 1,000 units of type size

Both typefaces are under the SIL Open Font License, whose text for each lies beside them.

Each holds the characters in `CHARACTERS` and no others. `figures.py` reads these files
with the standard library, so drawing a figure needs neither this script nor fonttools.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

FONTS = Path(__file__).resolve().parents[1] / "docs" / "assets" / "fonts"
CHARACTERS = "".join(map(chr, range(32, 127))) + "·–—−×→’“”…"


def cut(font, target):
    options = subset.Options()
    options.flavor = "woff2"
    options.layout_features = [*options.layout_features, "tnum"]
    # The names, and the copyright and licence that travel with the font.
    options.name_IDs = [0, 1, 2, 3, 4, 6, 13, 14]
    options.notdef_outline = True
    chooser = subset.Subsetter(options)
    chooser.populate(text=CHARACTERS)
    chooser.subset(font)
    font.flavor = "woff2"
    font.save(target)


def advances(font):
    """The advance of each character at 1,000 units to the em, and of a tabular figure where the face has them."""
    cmap, widths = font.getBestCmap(), font["hmtx"].metrics
    scale = 1000 / font["head"].unitsPerEm
    out = {}
    for character in CHARACTERS:
        if ord(character) not in cmap:
            raise SystemExit(f"{character!r} is not in {font['name'].getDebugName(4)}")
        out[character] = round(widths[cmap[ord(character)]][0] * scale)
    tabular = widths.get("zero.tf")
    return {"characters": out, "tabular": tabular and round(tabular[0] * scale)}


def renamed(font, family):
    for record in font["name"].names:
        if record.nameID in (1, 4, 16):
            record.string = family
        elif record.nameID == 6:
            record.string = family.replace(" ", "")
        elif record.nameID == 3:
            record.string = f"{family}: a subset of IBM Plex Mono Regular"
    return font


def main(argv=None):
    upright, italic, mono = (Path(p) for p in (sys.argv[1:] if argv is None else argv))
    FONTS.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for weight in (400, 500, 600):
        still = instancer.instantiateVariableFont(
            TTFont(upright), {"wdth": 100, "wght": weight}
        )
        metrics[f"sans-{weight}"] = advances(still)
    cut(
        instancer.instantiateVariableFont(
            TTFont(upright), {"wdth": 100, "wght": (400, 600)}
        ),
        FONTS / "sans.woff2",
    )
    slanted = instancer.instantiateVariableFont(
        TTFont(italic), {"wdth": 100, "wght": 400}
    )
    metrics["sans-italic"] = advances(slanted)
    cut(slanted, FONTS / "sans-italic.woff2")
    fixed = renamed(TTFont(mono), "Compache Figure Mono")
    metrics["mono"] = advances(fixed)
    cut(fixed, FONTS / "mono.woff2")
    (FONTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n",
        "utf-8",
    )
    for path in sorted(FONTS.glob("*.woff2")):
        print(f"{path.stat().st_size:>7,}  {path.relative_to(FONTS.parents[2])}")


if __name__ == "__main__":
    main()
