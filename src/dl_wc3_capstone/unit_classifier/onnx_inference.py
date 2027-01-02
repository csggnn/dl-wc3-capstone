"""Classifies Unit crops with a classifier stored in an ONNX file.

Requires onnxruntime, numpy and Pillow. This file has no imports from the rest of the package, so
an application can use a copy of it. `onnx_export.py` writes the ONNX file.
"""

import json
import math
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import onnxruntime as ort
import PIL.Image

RESAMPLING = {
    "bilinear": PIL.Image.Resampling.BILINEAR,
    "bicubic": PIL.Image.Resampling.BICUBIC,
}


def preprocess(image: PIL.Image.Image, preprocessing: dict[str, Any]) -> np.ndarray:
    """Convert a Unit crop to a normalized float32 array (channels, height, width).

    Gives the same values as `transforms.build_test_transform`.

    Args:
        image: The crop, in any PIL mode.
        preprocessing: Input settings from timm's `resolve_data_config`. Supports square inputs
            with `crop_mode` `center`.
    """
    _, height, width = preprocessing["input_size"]
    interpolation = preprocessing["interpolation"]
    if height != width or preprocessing["crop_mode"] != "center" or interpolation not in RESAMPLING:
        raise ValueError(f"unsupported preprocessing: {preprocessing}")

    image = image.convert("RGB")
    short_side = math.floor(height / preprocessing["crop_pct"])
    # The long side is rounded down, as in torchvision's `Resize`.
    size = [int(short_side * side / min(image.size)) for side in image.size]
    image = image.resize((size[0], size[1]), RESAMPLING[interpolation])
    left, top = round((size[0] - width) / 2), round((size[1] - height) / 2)
    image = image.crop((left, top, left + width, top + height))

    pixels = np.asarray(image, dtype=np.float32) / 255
    mean = np.array(preprocessing["mean"], dtype=np.float32)
    std = np.array(preprocessing["std"], dtype=np.float32)
    return ((pixels - mean) / std).transpose(2, 0, 1)


class OnnxClassifier:
    """A Unit classifier loaded from an ONNX file.

    `classes` holds the class names in class id order.
    `target` is the predicted label: `unit_type` or `player_color`.
    `preprocessing` holds the input settings from timm's `resolve_data_config`.
    """

    def __init__(
        self, model: str | os.PathLike[str] | bytes, providers: Sequence[str] | None = None
    ) -> None:
        """Load a model.

        Args:
            model: Path or content of the ONNX file.
            providers: ONNX Runtime execution providers, in order of preference. None selects
                the CPU.
        """
        source = model if isinstance(model, bytes) else os.fspath(model)
        self.session = ort.InferenceSession(
            source, providers=list(providers or ["CPUExecutionProvider"])
        )
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.classes: list[str] = json.loads(metadata["classes"])
        self.target = metadata["target"]
        self.preprocessing: dict[str, Any] = json.loads(metadata["preprocessing"])

    def logits(self, batch: np.ndarray) -> np.ndarray:
        """One row of class scores per image of a preprocessed batch (images, channels, h, w)."""
        return np.asarray(self.session.run(["logits"], {"crops": batch})[0])

    def classify(
        self, crops: Sequence[PIL.Image.Image], top_k: int = 1
    ) -> list[list[tuple[str, float]]]:
        """The `top_k` most probable classes of each crop, as (class name, softmax probability).

        The classes are in descending order of probability. `top_k` is limited to the number of
        classes.
        """
        if not crops:
            return []
        logits = self.logits(np.stack([preprocess(crop, self.preprocessing) for crop in crops]))
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        return [
            [(self.classes[i], float(row[i])) for i in np.argsort(-row)[:top_k]]
            for row in probabilities
        ]
