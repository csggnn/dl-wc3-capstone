"""Conversion of Unit crops to input tensors of the Unit classifier."""

from collections.abc import Callable
from typing import Any

import PIL.Image
import timm.data
import torch
from torchvision.transforms import Compose

# Turns a Unit crop into an input tensor of the model.
Transform = Callable[[PIL.Image.Image], torch.Tensor]


def build_test_transform(preprocessing: dict[str, Any]) -> Transform:
    """Build the transform without random changes, used for evaluation and inference.

    Args:
        preprocessing: Input settings of the pretrained model, from timm's
            `resolve_data_config`.
    """
    transform = timm.data.transforms_factory.create_transform(**preprocessing, is_training=False)
    # The return type of `create_transform` depends on its arguments.
    assert isinstance(transform, Compose)
    return transform
