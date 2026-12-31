"""Classifies Unit crops of an image with a classifier stored in MLflow."""

import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

import hydra
import mlflow
import PIL.Image
import torch
from omegaconf import DictConfig

from dl_wc3_capstone.data import box_pixels, crop_box
from dl_wc3_capstone.unit_classifier import model_store
from dl_wc3_capstone.unit_classifier.transforms import build_test_transform


@dataclass(frozen=True)
class ClassScore:
    """A class name with its softmax probability."""

    name: str
    probability: float


def crop_units(
    image: PIL.Image.Image, boxes: Sequence[Sequence[float]] | None
) -> list[PIL.Image.Image]:
    """RGB crops of `image`, one per COCO box [x, y, w, h]. None selects the whole image."""
    image = image.convert("RGB")
    if boxes is None:
        return [image]
    crops = []
    for bbox in boxes:
        box = crop_box(bbox, *image.size)
        if not box_pixels(box):
            raise ValueError(f"box {list(bbox)} is outside the {image.width}x{image.height} image")
        crops.append(image.crop(box))
    return crops


def classify(
    classifier: model_store.StoredClassifier, crops: Sequence[PIL.Image.Image], top_k: int = 1
) -> list[list[ClassScore]]:
    """The `top_k` most probable classes of each RGB crop, in descending order of probability.

    `top_k` is limited to the number of classes.
    """
    if not crops:
        return []
    transform = build_test_transform(classifier.preprocessing)
    batch = torch.stack([transform(crop) for crop in crops])
    with torch.inference_mode():
        probabilities = classifier.model(batch).softmax(dim=1)
    top = probabilities.topk(min(top_k, len(classifier.classes)), dim=1)
    return [
        [ClassScore(classifier.classes[i], p) for i, p in zip(ids, values, strict=True)]
        for ids, values in zip(top.indices.tolist(), top.values.tolist(), strict=True)
    ]


@hydra.main(version_base=None, config_path="../conf", config_name="unit_classifier_inference")
def main(cfg: DictConfig) -> None:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    boxes = None if cfg.boxes is None else [list(box) for box in cfg.boxes]
    with PIL.Image.open(pathlib.Path(cfg.image)) as image:
        crops = crop_units(image, boxes)

    classifier = model_store.load(cfg.model_uri)
    print(f"target: {classifier.target}")
    labels = ["image"] if boxes is None else [str(box) for box in boxes]
    for label, scores in zip(labels, classify(classifier, crops, cfg.top_k), strict=True):
        print(f"{label}: " + ", ".join(f"{s.name} {s.probability:.3f}" for s in scores))


if __name__ == "__main__":
    main()
