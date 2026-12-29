"""Tests of the labeler scripts that run without screenshots and models."""

import json
import pathlib

import export_unit_labels
import numpy as np
import pytest
import set_boxes
from bars import match_of, save_sheets
from build_unit_labels import color_of
from export_unit_labels import units_of
from PIL import Image
from suggest_types import check_codes
from unit_types import read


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


def test_save_sheets_deletes_existing_pages(tmp_path: pathlib.Path) -> None:
    cells = [Image.new("RGB", (4, 4))] * 3
    save_sheets(cells, 2, 1, tmp_path / "E01_M10")
    save_sheets(cells, 2, 1, tmp_path / "E01_M1")
    save_sheets(cells[:1], 2, 1, tmp_path / "E01_M1")
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["E01_M10_0.jpg", "E01_M10_1.jpg", "E01_M1_0.jpg"]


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


def test_export_deletes_existing_previews(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bar = [10, 10, 80, 25]
    label = {"bar": bar, "type": "OR_grunt", "color": "red", "box": [10, 20, 80, 90]}
    labels = {f: [label | {"needs_review": False}] for f in ("a.png", "b.png")}
    for f in labels:
        Image.new("RGB", (100, 100)).save(tmp_path / f)
    bars = {f: [{"id": i, "bar": bar, "kind": "unit", "mana": False}] for i, f in enumerate(labels)}
    (tmp_path / "health_bars.json").write_text(json.dumps(bars))
    (tmp_path / "sam_boxes.json").write_text("{}")
    monkeypatch.setattr(export_unit_labels, "cool_down", lambda: None)
    monkeypatch.setattr("sys.argv", ["export_unit_labels.py", str(tmp_path), str(tmp_path)])
    previews = tmp_path / "cvat" / "previews"
    for kind, expected in (("OR_grunt", ["a.jpg", "b.jpg"]), ("x", ["a.jpg"])):
        labels["b.png"][0]["type"] = kind
        (tmp_path / "labels.json").write_text(json.dumps(labels))
        export_unit_labels.main()
        assert sorted(p.name for p in previews.iterdir()) == expected


@pytest.mark.parametrize("box", ["nan,20,80,90", "10,20,inf,90", "80,20,10,90", "10,20,80"])
def test_set_boxes_rejects_invalid_boxes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, box: str
) -> None:
    monkeypatch.setattr("sys.argv", ["set_boxes.py", str(tmp_path), f"1={box}"])
    with pytest.raises(SystemExit, match="invalid box"):
        set_boxes.main()


def test_check_codes() -> None:
    names = np.array(["HU_knight", "OR_grunt", "creep"])
    check_codes({"E01_M1": ["HU", "OR"]}, names)
    for code in ("HUM", "UD", "cr", ""):
        with pytest.raises(ValueError, match="E01_M1"):
            check_codes({"E01_M1": ["HU", code]}, names)
