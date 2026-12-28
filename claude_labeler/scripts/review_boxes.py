"""Draw labeled units with their box and pixel rulers.

Usage: review_boxes.py IMAGE_DIR BATCH_DIR SELECTION...

A SELECTION is a unit type or a bar id. Each cell shows SIDE source pixels. Ticks mark every 50 px
and are numbered with image coordinates every 100 px. White is the health bar, red the box.
BATCH_DIR receives the sheets `review/zoom_<n>.jpg`.
"""

import pathlib
import sys

from bars import read_json, save_sheets
from export_unit_labels import units_of
from PIL import Image, ImageDraw

SIDE, COLS, ROWS = 420, 6, 5


def cell(im: Image.Image, bar: list, box: list, text: str) -> Image.Image:
    x0 = int((bar[0] + bar[2]) / 2 - SIDE / 2)
    y0 = int(bar[1] - SIDE * 0.3)
    c = im.crop((x0, y0, x0 + SIDE, y0 + SIDE))
    d = ImageDraw.Draw(c)
    d.rectangle([v - (x0, y0)[i % 2] for i, v in enumerate(bar)], outline="white")
    d.rectangle([v - (x0, y0)[i % 2] for i, v in enumerate(box)], outline="red", width=2)
    for v in range(-(-x0 // 50) * 50, x0 + SIDE, 50):
        d.line((v - x0, 0, v - x0, 5 if v % 100 else 10), fill="yellow", width=2)
        if v % 100 == 0:
            d.text((v - x0 + 2, 8), str(v), fill="yellow", font_size=17)
    for v in range(-(-y0 // 50) * 50, y0 + SIDE, 50):
        d.line((0, v - y0, 5 if v % 100 else 10, v - y0), fill="yellow", width=2)
        if v % 100 == 0:
            d.text((12, v - y0 - 9), str(v), fill="yellow", font_size=17)
    d.text((4, SIDE - 24), text, fill="white", font_size=20, stroke_width=3, stroke_fill="black")
    d.rectangle((0, 0, SIDE - 1, SIDE - 1), outline="black")
    return c


def main() -> None:
    root, batch = map(pathlib.Path, sys.argv[1:3])
    chosen = set(sys.argv[3:])
    bars, sam = read_json(batch / "health_bars.json"), read_json(batch / "sam_boxes.json")
    cells = []
    for f, labels in read_json(batch / "labels.json").items():
        with Image.open(root / f) as source:
            units = units_of(labels, bars[f], sam, source.size)
            picked = [u for u in units if {u["type"], str(u["id"])} & chosen]
            if picked:
                im = source.convert("RGB")
                cells += [cell(im, u["bar"], u["box"], f"{u['id']} {u['type']}") for u in picked]
    save_sheets(cells, COLS, ROWS, batch / "review" / "zoom")
    print(len(cells), "cells")


if __name__ == "__main__":
    main()
