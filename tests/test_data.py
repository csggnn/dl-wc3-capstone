import pathlib
from typing import Any

import PIL.Image
import pytest
import torchvision.transforms.functional as tf

from dl_wc3_capstone.data import UnitDataSet, crop_box

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "samples" / "coco"
ANNOTATIONS = SAMPLE / "annotations" / "instances_default.json"
# One folder per episode. Boxes have a category and a player color.
EPISODES = ROOT / "data" / "samples" / "coco_episodes"
EPISODE_ANNOTATIONS = EPISODES / "annotations" / "instances_default.json"
# bbox [x, y, w, h] of the `SAMPLE` annotations, by annotation id.
BOXES = {1: (502, 66, 58, 84), 2: (597, 211, 66, 80), 3: (251, 198, 49, 51)}


def dataset(split: str = "train", min_box_pixels: int = 0) -> UnitDataSet:
    return UnitDataSet(ANNOTATIONS, SAMPLE, [split], tf.to_tensor, min_box_pixels=min_box_pixels)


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


def test_small_boxes_are_skipped() -> None:
    # Crop pixel counts: 4872, 5280, 2499.
    assert len(dataset(min_box_pixels=2499)) == 3
    ds = dataset(min_box_pixels=2500)
    assert [ds.name(i) for i in range(len(ds))] == ["medieval_rts_1", "medieval_rts_2"]


def labels(folders: list[str], **kwargs: Any) -> list[str]:
    """Class name of each sample of `EPISODES`."""
    ds = UnitDataSet(EPISODE_ANNOTATIONS, EPISODES, folders, tf.to_tensor, **kwargs)
    return [ds.classes[ds[i][1]] for i in range(len(ds))]


def test_folders_select_the_samples() -> None:
    assert labels(["episode_1"]) == ["house", "tower", "unknown"]
    assert labels(["episode_2", "episode_3"]) == ["windmill", "castle", "tower", "house"]


def test_folder_without_boxes_keeps_every_class() -> None:
    ds = UnitDataSet(EPISODE_ANNOTATIONS, EPISODES, ["episode_4"], tf.to_tensor)
    assert len(ds) == 0
    assert ds.classes == ["castle", "house", "tower", "unknown", "windmill"]


def test_player_color_target() -> None:
    ds = UnitDataSet(
        EPISODE_ANNOTATIONS, EPISODES, ["episode_2"], tf.to_tensor, target="player_color"
    )
    assert ds.classes == ["green", "neutral", "red"]
    assert labels(["episode_1"], target="player_color") == ["green", "red", "neutral"]


def test_player_color_target_requires_the_attribute() -> None:
    with pytest.raises(ValueError, match="player_color"):
        UnitDataSet(ANNOTATIONS, SAMPLE, ["train"], tf.to_tensor, target="player_color")


def test_labels_outside_the_classes_are_skipped() -> None:
    assert labels(["episode_1", "episode_3"], classes=["house"]) == ["house", "house"]


def test_other_pools_every_label_except_unknown() -> None:
    assert labels(["episode_1"], classes=["house"], other=True) == ["house", "other"]


def test_classes_keep_their_order_and_other_is_last() -> None:
    ds = UnitDataSet(
        EPISODE_ANNOTATIONS,
        EPISODES,
        ["episode_1"],
        tf.to_tensor,
        classes=["tower", "house"],
        other=True,
    )
    assert ds.classes == ["tower", "house", "other"]


@pytest.mark.parametrize(
    ("folders", "kwargs", "message"),
    [
        (["episode_9"], {}, "episode_9"),
        (["episode_1"], {"classes": ["hose"]}, "hose"),
        (["episode_1"], {"classes": ["house", "house"]}, "duplicate"),
        (["episode_1"], {"other": True}, "requires a list"),
        (["episode_1"], {"target": "race"}, "race"),
    ],
)
def test_invalid_selection_is_rejected(
    folders: list[str], kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        labels(folders, **kwargs)
