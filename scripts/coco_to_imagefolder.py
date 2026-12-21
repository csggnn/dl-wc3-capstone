"""Crop the bounding boxes of a COCO annotation file into an ImageFolder dataset.

Input: a COCO JSON file and an image root that holds one folder per split,
e.g. `<images>/train/gp1.png`. The folder that holds an image names its split.

Output: `<out>/<split>/<category name>/<image stem>_<annotation id>.png`, one crop per
annotation, at native resolution, clipped to the image.
"""

import argparse
import json
import math
import pathlib

import PIL.Image


def path_component(name: str) -> str:
    if name in {"", ".", ".."} or "/" in name or "\\" in name:
        raise SystemExit(f"{name!r}: not a single path component")
    return name


def find_image(images: pathlib.Path, file_name: str) -> pathlib.Path:
    path_component(file_name)
    matches = [d / file_name for d in images.iterdir() if (d / file_name).is_file()]
    if len(matches) != 1:
        raise SystemExit(f"{file_name}: expected 1 match in {images}/*/, found {len(matches)}")
    return matches[0]


def crop_dataset(annotations: pathlib.Path, images: pathlib.Path, out: pathlib.Path) -> None:
    coco = json.loads(annotations.read_text())
    categories = {c["id"]: path_component(c["name"]) for c in coco["categories"]}
    paths = {im["id"]: find_image(images, im["file_name"]) for im in coco["images"]}

    out.mkdir(parents=True)  # Fails if `out` exists.
    for ann in coco["annotations"]:
        path = paths[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        with PIL.Image.open(path) as im:
            # The crop covers every pixel the box touches. PIL pads out-of-image areas;
            # the box is clipped to the image instead.
            crop = im.crop(
                (
                    max(0, math.floor(x)),
                    max(0, math.floor(y)),
                    min(im.width, math.ceil(x + w)),
                    min(im.height, math.ceil(y + h)),
                )
            )
        split = path.parent.name
        target = out / split / categories[ann["category_id"]]
        target.mkdir(parents=True, exist_ok=True)
        crop.save(target / f"{path.stem}_{ann['id']}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop COCO boxes into an ImageFolder dataset.")
    parser.add_argument("--annotations", type=pathlib.Path, required=True)
    parser.add_argument("--images", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    crop_dataset(args.annotations, args.images, args.out)


if __name__ == "__main__":
    main()
