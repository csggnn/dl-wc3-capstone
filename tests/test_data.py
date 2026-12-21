import pathlib

import PIL.Image
import pytest
import torchvision.transforms.functional as tf

from dl_wc3_capstone.data import UnitDataSet, crop_box

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "samples" / "coco"
ANNOTATIONS = SAMPLE / "annotations" / "instances_default.json"
# bbox [x, y, w, h] of the sample annotations, by annotation id.
BOXES = {1: (502, 66, 58, 84), 2: (597, 211, 66, 80), 3: (251, 198, 49, 51)}


def dataset(split: str = "train", min_box_pixels: int = 0) -> UnitDataSet:
    return UnitDataSet(ANNOTATIONS, SAMPLE, split, tf.to_tensor, min_box_pixels)


@pytest.mark.parametrize(
    ("bbox", "expected"),
    [
        ((10, 20, 30, 25), (10, 20, 40, 45)),
        ((10.5, 20.2, 30.1, 25.3), (10, 20, 41, 46)),
        ((-5, -3, 20, 10), (0, 0, 15, 7)),
        ((90, 45, 20, 10), (90, 45, 100, 50)),
    ],
)
def test_crop_box(bbox: tuple[float, ...], expected: tuple[int, ...]) -> None:
    assert crop_box(bbox, 100, 50) == expected


def test_classes_are_sorted_category_names() -> None:
    assert dataset().classes == ["castle", "house", "windmill"]


def test_samples_follow_coco_order() -> None:
    ds = dataset()
    assert [ds.name(i) for i in range(len(ds))] == [f"medieval_rts_{i}" for i in BOXES]
    assert [ds[i][1] for i in range(len(ds))] == [2, 0, 1]


def test_item_is_transformed_crop_class_and_index() -> None:
    ds = dataset()
    with PIL.Image.open(SAMPLE / "train" / "medieval_rts.png") as im:
        screenshot = im.convert("RGB")
    for index, (x, y, w, h) in enumerate(BOXES.values()):
        tensor, _, item_index = ds[index]
        assert item_index == index
        assert tensor.shape == (3, h, w)
        expected = screenshot.crop((x, y, x + w, y + h))
        assert ds.crop(index).tobytes() == expected.tobytes()


def test_split_without_boxes_keeps_every_class() -> None:
    ds = dataset("test")
    assert len(ds) == 0
    assert ds.classes == ["castle", "house", "windmill"]


def test_small_boxes_are_skipped() -> None:
    # Crop pixel counts: 4872, 5280, 2499.
    assert len(dataset(min_box_pixels=2499)) == 3
    ds = dataset(min_box_pixels=2500)
    assert [ds.name(i) for i in range(len(ds))] == ["medieval_rts_1", "medieval_rts_2"]
