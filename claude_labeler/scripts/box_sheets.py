"""Draw compact sheets of labeled units with their box, for a check of many boxes.

Usage: box_sheets.py IMAGE_DIR BATCH_DIR TYPE...

The number in a cell is the health bar id. A yellow box has `needs_review`. BATCH_DIR receives the
sheets `review/boxes_<n>.jpg`.
"""

import pathlib
import sys

from bars import Label, read_json, save_sheets
from export_unit_labels import units_of
from PIL import Image, ImageDraw
from thermal import cool_down

SIDE, CELL, COLS, ROWS = 360, 180, 12, 10


def cell(im: Image.Image, u: Label) -> Image.Image:
    left, top, right, bottom = u["box"]
    x, y = int((left + right - SIDE) / 2), int((top + bottom - SIDE) / 2)
    c = im.crop((x, y, x + SIDE, y + SIDE)).resize((CELL, CELL))
    d = ImageDraw.Draw(c)
    k = CELL / SIDE
    color = "yellow" if u["needs_review"] else "red"
    d.rectangle([(v - (x, y)[i % 2]) * k for i, v in enumerate(u["box"])], outline=color)
    at = (3, CELL - 17)
    d.text(at, str(u["id"]), fill="white", font_size=15, stroke_width=2, stroke_fill="black")
    d.rectangle((0, 0, CELL - 1, CELL - 1), outline="black")
    return c


def main() -> None:
    root, batch = map(pathlib.Path, sys.argv[1:3])
    types = set(sys.argv[3:])
    bars, sam = read_json(batch / "health_bars.json"), read_json(batch / "sam_boxes.json")
    cells = []
    for f, labels in read_json(batch / "labels.json").items():
        with Image.open(root / f) as source:
            units = units_of(labels, bars[f], sam, source.size)
            picked = [u for u in units if u["type"] in types]
            if picked:
                cool_down()
                im = source.convert("RGB")
                cells += [cell(im, u) for u in picked]
    save_sheets(cells, COLS, ROWS, batch / "review" / "boxes")
    print(len(cells), "cells")


if __name__ == "__main__":
    main()
