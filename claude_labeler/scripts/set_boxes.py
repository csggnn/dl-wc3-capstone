"""Set body boxes by hand in the unit labels of a batch.

Usage: set_boxes.py BATCH_DIR ID=LEFT,TOP,RIGHT,BOTTOM ...

ID is a health bar id. Changes `labels.json`.
"""

import math
import pathlib
import sys

from bars import read_json, write_labels


def main() -> None:
    batch = pathlib.Path(sys.argv[1])
    boxes = {}
    for arg in sys.argv[2:]:
        bar_id, _, values = arg.partition("=")
        box = [float(v) for v in values.split(",")]
        if (
            len(box) != 4
            or not all(map(math.isfinite, box))
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            sys.exit(f"invalid box: {arg}")
        boxes[int(bar_id)] = box
    labels = read_json(batch / "labels.json")
    count = 0
    for f, found in read_json(batch / "health_bars.json").items():
        ids = {tuple(b["bar"]): b["id"] for b in found}
        for u in labels[f]:
            box = boxes.get(ids[tuple(u["bar"])])
            if box:
                u["box"] = box
                count += 1
    write_labels(batch / "labels.json", labels)
    print(count, "of", len(boxes), "boxes set")


if __name__ == "__main__":
    main()
