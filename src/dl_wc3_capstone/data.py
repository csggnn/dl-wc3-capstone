"""Unit samples: bounding box crops of gameplay screenshots, read from a COCO annotation file."""

import collections
import json
import math
import pathlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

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


Target = Literal["unit_type", "player_color"]

# Class that pools the labels outside the selected classes.
OTHER = "other"
# Label of a unit that the labeler could not identify. It is not pooled into `OTHER`.
UNKNOWN = "unknown"


def read_labels(coco: dict[str, Any], target: Target) -> dict[int, str]:
    """Label of each annotation of a COCO file, by annotation id.

    The label is the category name for `unit_type`, and the `player_color` attribute for
    `player_color`.
    """
    if target == "unit_type":
        names = {c["id"]: c["name"] for c in coco["categories"]}
        return {a["id"]: names[a["category_id"]] for a in coco["annotations"]}
    if target == "player_color":
        labels = {a["id"]: a.get("attributes", {}).get(target) for a in coco["annotations"]}
        missing = sum(label is None for label in labels.values())
        if missing:
            raise ValueError(f"{missing} annotations have no {target} attribute")
        return labels
    raise ValueError(f"unknown target: {target!r}")


def select_classes(
    available: Iterable[str], classes: Sequence[str] | None, other: bool
) -> list[str]:
    """Class names in class id order.

    `classes` keeps its order. None selects every name of `available`, in alphabetical order.
    `other` adds the class `OTHER` at the end.
    """
    names = set(available)
    if classes is None:
        if other:
            raise ValueError(f"the class {OTHER!r} requires a list of classes")
        return sorted(names)
    if len(set(classes)) != len(classes):
        raise ValueError("duplicate names in classes")
    if missing := sorted(set(classes) - names):
        raise ValueError(f"classes not in the annotation file: {missing}")
    if other and OTHER in classes:
        raise ValueError(f"{OTHER!r} is both a selected class and the pooled class")
    return [*classes, OTHER] if other else list(classes)


class UnitDataSet(t_data.Dataset):
    """Bounding boxes of the screenshots in `folders`, cropped when loaded.

    `images` holds one level of folders. `folders` names those that belong to the dataset.
    `target` selects the label to predict. `classes` and `other` define the classes, see
    `select_classes`. The classes do not depend on `folders`.

    A box whose label is not in `classes` is skipped. With `other`, it gets the class `OTHER`,
    except for the label `UNKNOWN`, which is skipped.
    Boxes whose crop has fewer than `min_box_pixels` pixels are skipped.
    Samples follow the order of the annotations in the COCO file.
    """

    def __init__(
        self,
        annotations: pathlib.Path,
        images: pathlib.Path,
        folders: Sequence[str],
        transform: Callable[[PIL.Image.Image], torch.Tensor],
        *,
        target: Target = "unit_type",
        classes: Sequence[str] | None = None,
        other: bool = False,
        min_box_pixels: int = 0,
    ) -> None:
        super().__init__()
        if missing := [f for f in folders if not (images / f).is_dir()]:
            raise ValueError(f"folders not in {images}: {missing}")
        self._transform = transform
        coco = json.loads(annotations.read_text())

        labels = read_labels(coco, target)
        # Categories without boxes are classes too.
        available = (
            [c["name"] for c in coco["categories"]] if target == "unit_type" else labels.values()
        )
        self.classes: list[str] = select_classes(available, classes, other)
        class_ids = {name: i for i, name in enumerate(self.classes)}

        paths: dict[int, pathlib.Path] = {}
        sizes: dict[int, tuple[int, int]] = {}
        for im in coco["images"]:
            path = find_image(images, im["file_name"])
            if path.parent.name in folders:
                paths[im["id"]] = path
                with PIL.Image.open(path) as image:
                    sizes[im["id"]] = image.size

        self._samples: list[Sample] = []
        for ann in coco["annotations"]:
            image_id = ann["image_id"]
            if image_id not in paths:
                continue
            label = labels[ann["id"]]
            if other and label not in class_ids and label != UNKNOWN:
                label = OTHER
            if label not in class_ids:
                continue
            box = crop_box(ann["bbox"], *sizes[image_id])
            if box_pixels(box) < min_box_pixels:
                continue
            path = paths[image_id]
            self._samples.append(Sample(path, box, class_ids[label], f"{path.stem}_{ann['id']}"))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        """Transformed crop, class id and index of sample `index`."""
        return self._transform(self.crop(index)), self._samples[index].class_id, index

    def class_counts(self) -> dict[str, int]:
        """Number of samples of each class, in class id order."""
        counts = collections.Counter(sample.class_id for sample in self._samples)
        return {name: counts[i] for i, name in enumerate(self.classes)}

    def crop(self, index: int) -> PIL.Image.Image:
        """Untransformed RGB crop of sample `index`."""
        sample = self._samples[index]
        with PIL.Image.open(sample.image) as im:
            return im.convert("RGB").crop(sample.box)

    def name(self, index: int) -> str:
        """Display name `<image stem>_<annotation id>` of sample `index`."""
        return self._samples[index].name
