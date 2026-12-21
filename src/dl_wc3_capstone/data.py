"""Unit samples: bounding box crops of gameplay screenshots, read from a COCO annotation file."""

import json
import math
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import PIL.Image
import torch
import torch.utils.data as t_data


def crop_box(bbox: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    """PIL crop box (left, upper, right, lower) of a COCO `bbox` [x, y, w, h].

    The crop covers every pixel the box touches, clipped to a `width` x `height` image.
    """
    x, y, w, h = bbox
    return (
        max(0, math.floor(x)),
        max(0, math.floor(y)),
        min(width, math.ceil(x + w)),
        min(height, math.ceil(y + h)),
    )


def box_pixels(box: tuple[int, int, int, int]) -> int:
    left, upper, right, lower = box
    return max(0, right - left) * max(0, lower - upper)


def find_image(images: pathlib.Path, file_name: str) -> pathlib.Path:
    """Path of `file_name` in the one folder of `images` that holds it."""
    if file_name in {"", ".", ".."} or "/" in file_name or "\\" in file_name:
        raise ValueError(f"{file_name!r}: not a single path component")
    matches = [d / file_name for d in images.iterdir() if (d / file_name).is_file()]
    if len(matches) != 1:
        raise ValueError(f"{file_name}: expected 1 match in {images}/*/, found {len(matches)}")
    return matches[0]


@dataclass(frozen=True)
class Sample:
    image: pathlib.Path
    box: tuple[int, int, int, int]
    class_id: int
    name: str


class UnitDataSet(t_data.Dataset):
    """Bounding boxes of one split, cropped from their screenshot when loaded.

    `images` holds one folder per split. The folder that holds a screenshot names its split.
    Class ids index the COCO category names in alphabetical order. Every category is a class
    in every split. Boxes whose crop has fewer than `min_box_pixels` pixels are skipped.
    Samples follow the order of the annotations in the COCO file.
    """

    def __init__(
        self,
        annotations: pathlib.Path,
        images: pathlib.Path,
        split: str,
        transform: Callable[[PIL.Image.Image], torch.Tensor],
        min_box_pixels: int = 0,
    ) -> None:
        super().__init__()
        self._transform = transform
        coco = json.loads(annotations.read_text())

        self.classes: list[str] = sorted(c["name"] for c in coco["categories"])
        class_ids = {c["id"]: self.classes.index(c["name"]) for c in coco["categories"]}

        paths: dict[int, pathlib.Path] = {}
        sizes: dict[int, tuple[int, int]] = {}
        for im in coco["images"]:
            path = find_image(images, im["file_name"])
            if path.parent.name == split:
                paths[im["id"]] = path
                with PIL.Image.open(path) as image:
                    sizes[im["id"]] = image.size

        self._samples: list[Sample] = []
        for ann in coco["annotations"]:
            image_id = ann["image_id"]
            if image_id not in paths:
                continue
            box = crop_box(ann["bbox"], *sizes[image_id])
            if box_pixels(box) < min_box_pixels:
                continue
            path = paths[image_id]
            self._samples.append(
                Sample(path, box, class_ids[ann["category_id"]], f"{path.stem}_{ann['id']}")
            )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        """Transformed crop, class id and index of sample `index`."""
        return self._transform(self.crop(index)), self._samples[index].class_id, index

    def crop(self, index: int) -> PIL.Image.Image:
        """Untransformed RGB crop of sample `index`."""
        sample = self._samples[index]
        with PIL.Image.open(sample.image) as im:
            return im.convert("RGB").crop(sample.box)

    def name(self, index: int) -> str:
        """Display name `<image stem>_<annotation id>` of sample `index`."""
        return self._samples[index].name
