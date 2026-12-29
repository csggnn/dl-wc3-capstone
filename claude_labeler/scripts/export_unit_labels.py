"""Write the unit labels of a batch as a CVAT import package.

Usage: export_unit_labels.py IMAGE_DIR BATCH_DIR

Reads `health_bars.json`, `sam_boxes.json` and `labels.json`. A box set by hand replaces the SAM
box. `cvat/` in BATCH_DIR receives `images.zip`, `instances_default.json` (COCO 1.0), `labels.json`
(CVAT label constructor, raw format) and `previews/`. Images in the package have no subfolder.
Existing previews are deleted.

Each label has the attributes `player_color` and `needs_review`. `needs_review` is set for an
uncertain label, a SAM box with an unusual size or a low score, a truncated health bar, and two
boxes that overlap by more than MAX_IOU.

A unit with a box side below MIN_SIDE after clipping to the image is left out and printed. An image
without a box is left out and printed.
"""

import json
import pathlib
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

from bars import Bar, Label, prompt_box, read_json
from PIL import Image, ImageDraw
from thermal import cool_down

MAX_IOU, MIN_SCORE, MIN_BAR = 0.5, 0.6, 62
MIN_RATIO, MAX_RATIO = 0.3, 2.2
MIN_SIDE = 10
COLORS = {
    "red": "#ff3030",
    "blue": "#5080ff",
    "teal": "#20e0c0",
    "purple": "#c050ff",
    "yellow": "#ffff30",
    "orange": "#ff9020",
    "green": "#30ff30",
    "pink": "#ff80d0",
    "neutral": "#ffffff",
}


def iou(p: list[float], q: list[float]) -> float:
    w = max(min(p[2], q[2]) - max(p[0], q[0]), 0)
    h = max(min(p[3], q[3]) - max(p[1], q[1]), 0)
    areas = sum((b[2] - b[0]) * (b[3] - b[1]) for b in (p, q))
    return w * h / (areas - w * h)


def units_of(
    labels: list[Label], bars: list[Bar], sam: dict[str, list], size: tuple[int, int]
) -> list[Label]:
    """Labeled units of an image with their bar id, a clipped box and the final review flag."""
    by_bar = {tuple(b["bar"]): b for b in bars}
    out = []
    for u in labels:
        if u["type"] == "x":
            continue
        b = by_bar[tuple(u["bar"])]
        box, review = u["box"], u["needs_review"]
        if not box:
            box, score, ratio = sam[str(b["id"])]
            if not MIN_RATIO <= ratio <= MAX_RATIO:
                box, review = prompt_box(b), True
            review |= score < MIN_SCORE or b["bar"][2] - b["bar"][0] < MIN_BAR
        box = [round(min(max(v, 0), m), 1) for v, m in zip(box, size * 2, strict=True)]
        if box[2] - box[0] < MIN_SIDE or box[3] - box[1] < MIN_SIDE:
            print("body outside the image: bar", b["id"], u["type"])
            continue
        out.append(u | {"id": b["id"], "box": box, "needs_review": review})
    crowded = [
        any(iou(u["box"], q["box"]) > MAX_IOU for q in out[:i] + out[i + 1 :])
        for i, u in enumerate(out)
    ]
    return [u | {"needs_review": u["needs_review"] or c} for u, c in zip(out, crowded, strict=True)]


def preview(source: pathlib.Path, units: list[Label], target: pathlib.Path) -> None:
    cool_down()
    with Image.open(source) as image:
        im = image.convert("RGB")
    d = ImageDraw.Draw(im)
    for u in units:
        c = COLORS[u["color"]]
        d.rectangle(u["box"], outline=c, width=3)
        text = u["type"] + "?" * u["needs_review"]
        at = (u["box"][0], u["box"][3])
        d.text(at, text, fill=c, font_size=20, stroke_width=3, stroke_fill="black")
    im.save(target, quality=80)


def annotation(u: Label) -> dict:
    left, top, right, bottom = u["box"]
    w, h = round(right - left, 1), round(bottom - top, 1)
    return {
        "segmentation": [],
        "area": round(w * h, 1),
        "bbox": [left, top, w, h],
        "iscrowd": 0,
        "attributes": {
            "occluded": False,
            "rotation": 0.0,
            "player_color": u["color"],
            "needs_review": u["needs_review"],
        },
    }


def label_constructor(types: list[str]) -> list[dict]:
    def attribute(name: str, kind: str, values: list[str], default: str) -> dict:
        return {
            "name": name,
            "input_type": kind,
            "mutable": False,
            "values": values,
            "default_value": default,
        }

    attributes = [
        attribute("player_color", "select", list(COLORS), "neutral"),
        attribute("needs_review", "checkbox", ["false"], "false"),
    ]
    return [{"name": t, "type": "rectangle", "attributes": attributes} for t in types]


def main() -> None:
    root, batch = map(pathlib.Path, sys.argv[1:3])
    out = batch / "cvat"
    (out / "previews").mkdir(parents=True, exist_ok=True)
    bars, sam = read_json(batch / "health_bars.json"), read_json(batch / "sam_boxes.json")
    labels = read_json(batch / "labels.json")
    types = sorted({u["type"] for us in labels.values() for u in us} - {"x", "unknown"})
    types.append("unknown")
    category = {name: i for i, name in enumerate(types, 1)}
    images, annotations, jobs = [], [], []
    for f, items in labels.items():
        name = pathlib.Path(f).name
        with Image.open(root / f) as im:
            size = im.size
        units = units_of(items, bars[f], sam, size)
        if not units:
            print("image without boxes:", f)
            continue
        i = len(images) + 1
        images.append({"id": i, "width": size[0], "height": size[1], "file_name": name})
        for u in units:
            ids = {"id": len(annotations) + 1, "image_id": i, "category_id": category[u["type"]]}
            annotations.append(ids | annotation(u))
        jobs.append((root / f, units, out / "previews" / f"{pathlib.Path(f).stem}.jpg"))
    coco = {
        "licenses": [{"name": "", "id": 0, "url": ""}],
        "info": {},
        "categories": [{"id": i, "name": k, "supercategory": ""} for k, i in category.items()],
        "images": images,
        "annotations": annotations,
    }
    (out / "instances_default.json").write_text(json.dumps(coco))
    (out / "labels.json").write_text(json.dumps(label_constructor(types), indent=1))
    for old in (out / "previews").glob("*.jpg"):
        old.unlink()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: preview(*j), jobs))
    with zipfile.ZipFile(out / "images.zip", "w", zipfile.ZIP_STORED) as z:
        for source, _, _ in jobs:
            z.write(source, source.name)
    review = sum(a["attributes"]["needs_review"] for a in annotations)
    print(len(images), "images", len(annotations), "boxes", review, "to review")


if __name__ == "__main__":
    main()
