"""Tests of the labeler scripts that run without screenshots and models."""

import copy
import json
import pathlib

import merge_labels
import pytest
from bars import match_of
from build_unit_labels import color_of
from export_unit_labels import units_of
from unit_types import read


def coco(names: list[str], categories: dict[int, str], boxes: list[tuple[int, int]]) -> dict:
    """COCO data with 100x100 images, numbered from 1, and boxes (image id, category id)."""
    return {
        "categories": [{"id": i, "name": n, "supercategory": ""} for i, n in categories.items()],
        "images": [
            {"id": i, "file_name": n, "width": 100, "height": 100} for i, n in enumerate(names, 1)
        ],
        "annotations": [
            {"id": i, "image_id": im, "category_id": c, "bbox": [10, 10, 20, 20]}
            for i, (im, c) in enumerate(boxes, 1)
        ],
    }


OLD = coco(["a.jpg", "b.jpg"], {1: "HU_knight", 2: "OR_grunt"}, [(1, 1), (2, 2)])
# `b.jpg` is in both files. The category ids differ from OLD.
NEW = coco(["b.jpg", "c.jpg"], {1: "OR_grunt", 2: "NE_archer"}, [(1, 2), (2, 1), (2, 2)])


def test_merge_keeps_existing_labels() -> None:
    before = copy.deepcopy((OLD, NEW))
    merged, skipped = merge_labels.merge(OLD, NEW)
    assert before == (OLD, NEW)
    assert skipped == ["b.jpg"]
    for key in ("categories", "images", "annotations"):
        assert merged[key][: len(OLD[key])] == OLD[key]


def test_merge_maps_ids_of_new_images() -> None:
    merged, _ = merge_labels.merge(OLD, NEW)
    names = {c["id"]: c["name"] for c in merged["categories"]}
    assert [i["file_name"] for i in merged["images"]] == ["a.jpg", "b.jpg", "c.jpg"]
    added = merged["annotations"][2:]
    assert [names[a["category_id"]] for a in added] == ["OR_grunt", "NE_archer"]
    assert [(a["id"], a["image_id"]) for a in added] == [(3, 3), (4, 3)]
    merge_labels.check(merged)


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c["images"][1].update(file_name="b.jpg"),
        lambda c: c["images"][1].update(file_name="E01/c.jpg"),
        lambda c: c["annotations"][0].update(category_id=9),
        lambda c: c["annotations"][0].update(image_id=9),
        lambda c: c["annotations"][0].update(bbox=[90, 10, 20, 20]),
        lambda c: c["annotations"][0].update(bbox=[10, 10, 0, 20]),
    ],
)
def test_merge_rejects_invalid_files(change) -> None:
    new = copy.deepcopy(NEW)
    change(new)
    with pytest.raises(ValueError):
        merge_labels.merge(OLD, new)


def run_merge(monkeypatch: pytest.MonkeyPatch, target: pathlib.Path, new: dict) -> None:
    source = target.parent.parent / "new.json"
    source.write_text(json.dumps(new))
    monkeypatch.setattr("sys.argv", ["merge_labels.py", str(target), str(source)])
    merge_labels.main()


def test_merge_writes_a_backup(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "annotations"
    folder.mkdir()
    target = folder / "instances_default.json"
    target.write_text(json.dumps(OLD))
    run_merge(monkeypatch, target, OLD)
    assert list(folder.iterdir()) == [target]
    run_merge(monkeypatch, target, NEW)
    [backup] = folder.glob("instances_default.backup-*.json")
    assert json.loads(backup.read_text()) == OLD
    assert json.loads(target.read_text()) == merge_labels.merge(OLD, NEW)[0]


def test_read_types() -> None:
    matches = {1: "E01_M1", 2: "E01_M1", 3: "E01_M2", 4: "E01_M1", 5: "E01_M1"}
    text = "# comment\n@E01_M1\nOR_grunt 1-3 4?\nx 5\n@E01_M2\nHU_knight? 3\n"
    assert read(text, matches) == {
        1: ("OR_grunt", False),
        2: ("OR_grunt", False),
        3: ("HU_knight", True),
        4: ("OR_grunt", True),
        5: ("x", False),
    }


@pytest.mark.parametrize("line", ["OR_grunt 3", "OR_grunt 7-9", "OR_grunt 1 1"])
def test_read_types_rejects_unknown_and_repeated_bars(line: str) -> None:
    with pytest.raises(ValueError):
        read(f"@E01_M1\n{line}\n", {1: "E01_M1", 3: "E01_M2"})


def test_match_of() -> None:
    assert match_of("BLH_E01/BLH_E01_M2_0330.jpg") == "E01_M2"
    with pytest.raises(ValueError):
        match_of("BLH_E01/screenshot.jpg")


def test_color_of_uses_the_longest_key() -> None:
    table = {"E01_M1": {"HU": "red", "HU_knight": "blue?"}, "ids": {"teal": [7]}}
    assert color_of("E01_M1", 1, "HU_priest", table) == "red"
    assert color_of("E01_M1", 1, "HU_knight", table) == "blue?"
    assert color_of("E01_M1", 7, "HU_knight", table) == "teal"
    assert color_of("E01_M1", 1, "OR_grunt", table) == "neutral?"
    assert color_of("E01_M1", 7, "creep", table) == "neutral"


def test_units_of_prefers_the_box_set_by_hand() -> None:
    bars = [
        {"id": 1, "bar": [10, 10, 80, 25], "kind": "unit", "mana": False},
        {"id": 2, "bar": [200, 10, 270, 25], "kind": "unit", "mana": False},
        {"id": 3, "bar": [300, 10, 370, 25], "kind": "unit", "mana": False},
    ]
    label = {"type": "OR_grunt", "color": "red", "needs_review": False}
    labels = [
        label | {"bar": bars[0]["bar"], "box": [-5, 20, 80, 90]},
        label | {"bar": bars[1]["bar"], "box": None},
        label | {"bar": bars[2]["bar"], "box": None, "type": "x"},
    ]
    sam = {"1": [[0, 0, 50, 50], 0.9, 1.0], "2": [[200, 20, 270, 90], 0.4, 1.0]}
    units = units_of(labels, bars, sam, (400, 100))
    assert [(u["id"], u["box"], u["needs_review"]) for u in units] == [
        (1, [0, 20, 80, 90], False),
        (2, [200, 20, 270, 90], True),
    ]
