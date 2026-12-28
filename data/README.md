# Data

Tracked files: this README and `samples/`.

## Samples

- `samples/*.png`: item icons (armor, shield, sword) that `scripts/check_pretrained_imagenet.py` classifies with the pretrained ImageNet model. Source: [OSARE Weapon Icons](https://opengameart.org/content/osare-weapon-icons) by blarumyrran, CC0 (`steel_armor.png`, `buckler.png`, `longsword.png`).
- `samples/coco/`: one game screenshot with 3 COCO bounding boxes (`windmill`, `castle`, `house`), in the layout of a CVAT COCO 1.0 export. `tests/test_data.py` crops it with `UnitDataSet`. Source: `sample.png` of [Medieval RTS](https://kenney.nl/assets/medieval-rts) by Kenney, CC0.
- `samples/coco_episodes/`: 4 screenshots, one per episode folder, with 7 COCO bounding boxes. Each box has a category and a `player_color` attribute. `episode_4` has no boxes. `tests/test_data.py` selects folders, labels and classes from it with `UnitDataSet`. The screenshots are cut from the image in `samples/coco/`.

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
│   └── archived/                       deprecated datasets used by earlier versions
└── mlflow/
    ├── mlflow.db                       runs, parameters, metrics
    └── artifacts/                      logged models and files
```

- `instances_default.json` holds the Unit bounding boxes of all screenshots, in COCO format.
- In `src/dl_wc3_capstone/conf/t1_unit_classifier.yaml`, `data.root` points to `wc3_t1_screenshot_set_001` and `data.annotations` to its `instances_default.json`.
- The folder that holds a screenshot, `train/` or `test/`, names the split of its boxes.

## Unit samples

`UnitDataSet` in `src/dl_wc3_capstone/data.py` crops each bounding box from its screenshot when the sample is loaded. No crops are stored.

- The crop covers every pixel the box touches, clipped to the screenshot.
- Boxes whose crop has fewer than `data.min_box_pixels` pixels are skipped. Default: 1024.
- Class ids index the COCO category names in alphabetical order, e.g. `OR_grunt`. Every category is a class in every split, also with no boxes in that split.
- The number of COCO categories equals `model.num_classes`.
- A sample's display name is `<screenshot stem>_<annotation id>`. CVAT can renumber annotation ids between exports.
