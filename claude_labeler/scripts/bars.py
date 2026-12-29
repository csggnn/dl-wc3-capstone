"""Health bar records, unit labels and sheets shared by the labeler scripts.

A health bar record holds:
- `id`: number of the bar in its batch.
- `bar`: pixel rectangle [left, top, right, bottom].
- `kind`: `unit`, `hero` or `building`. A hint from the bar size and frame.
- `mana`: a mana bar follows below the health bar.

A unit label holds `bar`, `type`, `color`, `box` and `needs_review`. `box` is null, or a body box
set by hand. Type `x` is a bar without a labeled unit.

Both are stored as JSON objects that map an image path, relative to the image folder, to a list.
"""

import json
import pathlib
import re
from collections.abc import Sequence
from typing import Any

from PIL import Image

Bar = dict[str, Any]
Label = dict[str, Any]

# Bars of this width or more belong to buildings.
MAX_WIDTH = 260


def match_of(image: str) -> str:
    """Match of an image path, e.g. `E01_M1` for `BLH_E01/BLH_E01_M1_0330.jpg`."""
    found = re.search(r"(?:^|_)(E\d+_M\d+)_", pathlib.Path(image).name)
    if not found:
        raise ValueError(f"{image}: no episode and match (E<n>_M<n>_) in the file name")
    return found[1]


def is_unit_bar(b: Bar) -> bool:
    return b["bar"][2] - b["bar"][0] < MAX_WIDTH


def prompt_box(b: Bar) -> list[float]:
    """Body box expected below a health bar."""
    left, _, right, bottom = b["bar"]
    w, y = right - left, bottom + (15 if b["mana"] else -5)
    x = (left + right) / 2
    return [x - 0.6 * w, y, x + 0.6 * w, y + w * (1.1 if b["mana"] else 1.0)]


def read_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_labels(path: pathlib.Path, labels: dict[str, list[Label]]) -> None:
    """Write unit labels with one image per line."""
    rows = (f" {json.dumps(f)}: {json.dumps(us)}" for f, us in labels.items())
    path.write_text("{\n" + ",\n".join(rows) + "\n}\n")


def save_sheets(cells: Sequence[Image.Image], cols: int, rows: int, prefix: pathlib.Path) -> None:
    """Tile cells of one size into the images `<prefix>_<n>.jpg`. Existing ones are deleted."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for old in prefix.parent.glob(f"{prefix.name}_*.jpg"):
        old.unlink()
    for n in range(0, len(cells), cols * rows):
        part = cells[n : n + cols * rows]
        w, h = part[0].size
        sheet = Image.new("RGB", (cols * w, -(-len(part) // cols) * h))
        for k, c in enumerate(part):
            sheet.paste(c, (k % cols * w, k // cols * h))
        sheet.save(f"{prefix}_{n // (cols * rows)}.jpg", quality=88)
