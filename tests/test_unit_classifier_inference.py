import PIL.Image
import pytest
import torch

from dl_wc3_capstone.unit_classifier.inference import classify, crop_units
from dl_wc3_capstone.unit_classifier.model_store import StoredClassifier

PREPROCESSING = {
    "input_size": (3, 32, 32),
    "interpolation": "bicubic",
    "mean": (0.5, 0.5, 0.5),
    "std": (0.5, 0.5, 0.5),
}


class MeanColor(torch.nn.Module):
    """The logits of an image are the means of its channels, times 10."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3)) * 10


@pytest.fixture
def color_classifier() -> StoredClassifier:
    return StoredClassifier(MeanColor(), PREPROCESSING, ["red", "green", "blue"], "player_color")


def test_crops_follow_the_boxes() -> None:
    image = PIL.Image.new("RGBA", (100, 50))
    crops = crop_units(image, [[10, 5, 20, 30], [90, 40, 20, 20]])
    assert [crop.size for crop in crops] == [(20, 30), (10, 10)]
    assert {crop.mode for crop in crops} == {"RGB"}


def test_no_boxes_select_the_whole_image() -> None:
    assert [c.size for c in crop_units(PIL.Image.new("RGB", (100, 50)), None)] == [(100, 50)]


def test_box_outside_the_image_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside the 100x50 image"):
        crop_units(PIL.Image.new("RGB", (100, 50)), [[200, 0, 10, 10]])


def test_classes_are_sorted_by_probability(color_classifier: StoredClassifier) -> None:
    crops = [PIL.Image.new("RGB", (40, 60), color) for color in [(0, 100, 255), (255, 100, 0)]]
    results = classify(color_classifier, crops, top_k=5)
    assert [[s.name for s in scores] for scores in results] == [
        ["blue", "green", "red"],
        ["red", "green", "blue"],
    ]
    assert sum(s.probability for s in results[0]) == pytest.approx(1)


def test_top_k_limits_the_classes(color_classifier: StoredClassifier) -> None:
    [scores] = classify(color_classifier, [PIL.Image.new("RGB", (9, 9), "lime")])
    assert [s.name for s in scores] == ["green"]


def test_no_crops_return_no_results(color_classifier: StoredClassifier) -> None:
    assert classify(color_classifier, []) == []
