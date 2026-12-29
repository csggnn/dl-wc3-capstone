# Data

Tracked files: this README and `samples/`.

## Samples

- `samples/*.png`: item icons (armor, shield, sword) that `scripts/check_pretrained_imagenet.py` classifies with the pretrained ImageNet model. Source: [OSARE Weapon Icons](https://opengameart.org/content/osare-weapon-icons) by blarumyrran, CC0 (`steel_armor.png`, `buckler.png`, `longsword.png`).
- `samples/coco/`: one game screenshot with 3 COCO bounding boxes (`windmill`, `castle`, `house`), in the layout of a CVAT COCO 1.0 export. `tests/test_data.py` crops it with `UnitDataSet`. Source: `sample.png` of [Medieval RTS](https://kenney.nl/assets/medieval-rts) by Kenney, CC0.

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
│   ├── wc3_blh_full_001/               703 screenshots of YouTube videos
│   │   ├── BLH_E01/ to BLH_E17/        one folder per episode
│   │   ├── annotations/
│   │   │   └── instances_default.json
│   │   └── labeler/<batch>.json        reference labels for claude_labeler/
│   └── archived/                       deprecated datasets used by earlier versions
└── mlflow/
    ├── mlflow.db                       runs, parameters, metrics
    └── artifacts/                      logged models and files
```

- `instances_default.json` holds the Unit bounding boxes of all screenshots, in COCO format.
- The labels of `wc3_blh_full_001` come from `claude_labeler/`. A person reviewed `BLH_E01` and `BLH_E02`. The other episodes are not reviewed.
- In `wc3_blh_full_001`, file names in `instances_default.json` have no episode folder.
- In `src/dl_wc3_capstone/conf/t1_unit_classifier.yaml`, `data.root` points to `wc3_t1_screenshot_set_001` and `data.annotations` to its `instances_default.json`.
- The folder that holds a screenshot, `train/` or `test/`, names the split of its boxes.

## Unit samples

`UnitDataSet` in `src/dl_wc3_capstone/data.py` crops each bounding box from its screenshot when the sample is loaded. No crops are stored.

- The crop covers every pixel the box touches, clipped to the screenshot.
- Boxes whose crop has fewer than `data.min_box_pixels` pixels are skipped. Default: 1024.
- Class ids index the COCO category names in alphabetical order, e.g. `OR_grunt`. Every category is a class in every split, also with no boxes in that split.
- The number of COCO categories equals `model.num_classes`.
- A sample's display name is `<screenshot stem>_<annotation id>`. CVAT can renumber annotation ids between exports.
