# Data

Tracked files: this README and `samples/`.

## Samples

- `samples/*.png`: item icons (armor, shield, sword) that `scripts/check_pretrained_imagenet.py` classifies with the pretrained ImageNet model. Source: [OSARE Weapon Icons](https://opengameart.org/content/osare-weapon-icons) by blarumyrran, CC0 (`steel_armor.png`, `buckler.png`, `longsword.png`).
- `samples/coco/`: one game screenshot with 3 COCO bounding boxes (`windmill`, `castle`, `house`), in the layout of a CVAT COCO 1.0 export. `tests/test_coco_to_imagefolder.py` crops it with `scripts/coco_to_imagefolder.py`. Source: `sample.png` of [Medieval RTS](https://kenney.nl/assets/medieval-rts) by Kenney, CC0.

## Data folder

Datasets and the MLflow store live in one folder outside the repository. All worktrees use it.
The Hydra config holds its path as `data.dir`. Default: `~/Projects/dl-wc3-capstone-data`.
Another location: set the `WC3_DATA_DIR` environment variable, or override `data.dir=<path>`.

```
dl-wc3-capstone-data/
├── datasets/
│   ├── wc3_t1_screenshot_set_001/      gameplay screenshots
│   │   ├── train/<screenshot>.{png,jpg}
│   │   ├── test/<screenshot>.{png,jpg}
│   │   └── annotations/
│   │       └── instances_default.json
│   ├── wc3_t1_screenshot_crops_001/    one image per bounding box
│   │   ├── train/
│   │   │   ├── <unit_type>/
│   │   │   │   ├── <screenshot>_<annotation id>.png
│   │   │   │   └── ...
│   │   │   └── ...
│   │   └── test/
│   │       └── <unit_type>/...
│   └── archived/                       datasets that no code reads
└── mlflow/
    ├── mlflow.db                       runs, parameters, metrics
    └── artifacts/                      logged models and files
```

- `instances_default.json` holds the Unit bounding boxes of all screenshots, in COCO format.
- `data.root` in `src/dl_wc3_capstone/conf/config.yaml` points to `wc3_t1_screenshot_crops_001`.
- Each `<unit_type>` folder name is one class label, e.g. `OR_grunt`. Labels equal the COCO category names.
- `train` and `test` contain the same `<unit_type>` folders. A folder can be empty.
- The number of `<unit_type>` folders equals `model.num_classes`.

## Building the crops

`scripts/coco_to_imagefolder.py` crops each COCO bounding box at native resolution into `<out>/<split>/<unit_type>/<image stem>_<annotation id>.png`.

- The split of a crop is the folder that holds its screenshot in the COCO export (`train/` or `test/`).
- The script exits with an error if `<out>` exists.

Build `wc3_t1_screenshot_crops_001` from the labeled screenshots:

```
D=~/Projects/dl-wc3-capstone-data/datasets
uv run python scripts/coco_to_imagefolder.py \
  --annotations $D/wc3_t1_screenshot_set_001/annotations/instances_default.json \
  --images $D/wc3_t1_screenshot_set_001 \
  --out $D/wc3_t1_screenshot_crops_001
```
