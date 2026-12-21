import json
import pathlib
import subprocess
import sys

import PIL.Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "samples" / "coco"
ANNOTATIONS = SAMPLE / "annotations" / "instances_default.json"


def run_script(out: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "coco_to_imagefolder.py"),
            "--annotations",
            str(ANNOTATIONS),
            "--images",
            str(SAMPLE),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )


def test_sample_crops(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "crops"
    assert run_script(out).returncode == 0

    coco = json.loads(ANNOTATIONS.read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    expected = {
        out / "train" / names[a["category_id"]] / f"medieval_rts_{a['id']}.png": a["bbox"]
        for a in coco["annotations"]
    }
    assert set(out.rglob("*.png")) == set(expected)
    for path, (_, _, w, h) in expected.items():
        with PIL.Image.open(path) as im:
            assert im.size == (w, h)


def test_existing_output_fails(tmp_path: pathlib.Path) -> None:
    assert run_script(tmp_path).returncode != 0
