"""Add the images of a COCO file to the COCO file of a dataset.

Usage: merge_labels.py DATASET_COCO NEW_COCO

Images that DATASET_COCO already lists are skipped with their boxes. Its images, boxes and category
ids stay unchanged. Categories are matched by name, and missing ones are added. Images are matched
by file name.

The previous DATASET_COCO is kept as `<name>.backup-<time>.json` in the same folder. Without new
images, no file is written. If DATASET_COCO does not exist, it is created.
"""

import json
import pathlib
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime


def check(coco: dict) -> None:
    """Raise ValueError for repeated names, unknown ids and boxes outside their image."""
    for key, field in (("images", "file_name"), ("images", "id"), ("categories", "name")):
        repeated = [v for v, n in Counter(e[field] for e in coco[key]).items() if n > 1]
        if repeated:
            raise ValueError(f"{key}: repeated {field} {repeated}")
    images = {i["id"]: i for i in coco["images"]}
    categories = {c["id"] for c in coco["categories"]}
    for name in (i["file_name"] for i in coco["images"]):
        if pathlib.PurePath(name).name != name:
            raise ValueError(f"{name}: image name with a folder")
    for a in coco["annotations"]:
        if a["image_id"] not in images or a["category_id"] not in categories:
            raise ValueError(f"annotation {a['id']}: unknown image or category")
        im, (x, y, w, h) = images[a["image_id"]], a["bbox"]
        # Coordinates are rounded, so a box can exceed the image by less than a pixel.
        inside = x > -1 and y > -1 and x + w < im["width"] + 1 and y + h < im["height"] + 1
        if w <= 0 or h <= 0 or not inside:
            raise ValueError(f"annotation {a['id']}: box {a['bbox']} outside {im['file_name']}")


def merge(old: dict, new: dict) -> tuple[dict, list[str]]:
    """The COCO data of both, and the names of the skipped images. The arguments are unchanged."""
    check(new)
    known = {i["file_name"] for i in old["images"]}
    added = [i for i in new["images"] if i["file_name"] not in known]
    skipped = [i["file_name"] for i in new["images"] if i["file_name"] in known]
    boxes = defaultdict(list)
    for a in new["annotations"]:
        boxes[a["image_id"]].append(a)
    names = {c["id"]: c["name"] for c in new["categories"]}
    used = {names[a["category_id"]] for i in added for a in boxes[i["id"]]}

    categories = list(old["categories"])
    category = {c["name"]: c["id"] for c in categories}
    for name in sorted(used - set(category)):
        category[name] = max(category.values(), default=0) + 1
        categories.append({"id": category[name], "name": name, "supercategory": ""})
    images, annotations = list(old["images"]), list(old["annotations"])
    next_image = max((i["id"] for i in images), default=0) + 1
    next_box = max((a["id"] for a in annotations), default=0) + 1
    for image_id, im in enumerate(added, next_image):
        images.append(im | {"id": image_id})
        for a in boxes[im["id"]]:
            kind = category[names[a["category_id"]]]
            annotations.append(a | {"id": next_box, "image_id": image_id, "category_id": kind})
            next_box += 1
    return old | {"categories": categories, "images": images, "annotations": annotations}, skipped


def main() -> None:
    target, source = map(pathlib.Path, sys.argv[1:3])
    new = json.loads(source.read_text())
    empty = {"licenses": [], "info": {}, "categories": [], "images": [], "annotations": []}
    old = json.loads(target.read_text()) if target.exists() else empty
    result, skipped = merge(old, new)
    count = len(result["images"]) - len(old["images"])
    boxes = len(result["annotations"]) - len(old["annotations"])
    print(count, "images and", boxes, "boxes added,", len(skipped), "images skipped")
    if not count:
        return
    if target.exists():
        backup = target.with_suffix(f".backup-{datetime.now():%Y%m%d-%H%M%S}.json")
        shutil.copy2(target, backup)
        print("backup:", backup)
    part = target.with_suffix(".part")
    part.write_text(json.dumps(result))
    part.replace(target)


if __name__ == "__main__":
    main()
