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
│   ├── wc3_blh_full_001/               2352 screenshots of YouTube videos, 2234 with labels
│   │   ├── BLH_E01/ to BLH_E61/        one folder per episode
│   │   ├── annotations/
│   │   │   └── instances_default.json
│   │   └── labeler/<batch>.json        reference labels for claude_labeler/
│   ├── wc3_blh_incoming/               2560x960 screenshots without labels, BLH_E32/ and BLH_E38/
│   ├── wc3_blh_1080p_001/              1920x720 screenshots without labels, BLH_E52/ to BLH_E59/
│   └── archived/                       deprecated datasets used by earlier versions
├── labeler_batches/<batch>/            working files of claude_labeler/ batches, with the CVAT package in cvat/
└── mlflow/
    ├── mlflow.db                       runs, parameters, metrics
    └── artifacts/                      logged models and files
```

- `instances_default.json` holds the Unit bounding boxes of all screenshots, in COCO format.
- The labels of `wc3_blh_full_001` come from `claude_labeler/`. A person reviewed `BLH_E01` and `BLH_E02`. The other episodes are not reviewed.
- In `wc3_blh_full_001`, file names in `instances_default.json` have no episode folder.
- `instances_default.json` of `wc3_blh_full_001` has no entry for the 118 screenshots without labeled Units.
- `wc3_blh_full_001` has two splits. `blh_full_001.yaml` uses `BLH_E01` to `BLH_E17`. `blh_full_002.yaml` uses all 51 episodes: 31 train, 8 validation, 12 test.
- The labels of `BLH_E18` to `BLH_E20` come from the batch `blh_full_002`, and the labels of `BLH_E21` to `BLH_E61` from the batch `blh_full_003`. `labeler_batches/blh_full_003_test` holds the CVAT package of the 12 test episodes.
- The test labels of `blh_full_002.yaml` are not reviewed. The test score measures the agreement with the labels of `claude_labeler/`.
- `BLH_E32` and `BLH_E38` have one frozen frame each and are not labeled.
- The videos of `wc3_blh_1080p_001` are available up to 1080p. `claude_labeler/` requires screenshots of 2560x960 px, and enlarged 1920x720 px screenshots lose health bars.
- Episode numbers identify the video and can have gaps in a dataset.
- Each file in `src/dl_wc3_capstone/conf/dataset/` describes one dataset: `root` points to its folder and `annotations` to its `instances_default.json`.
- The folder that holds a screenshot assigns its boxes to a split. `train_folders`, `valid_folders` and `test_folders` in the dataset file list the folders of each split. `test_folders` can be empty.

## Unit samples

`UnitDataSet` in `src/dl_wc3_capstone/data.py` crops each bounding box from its screenshot when the sample is loaded. No crops are stored.

- The crop covers every pixel the box touches, clipped to the screenshot.
- Boxes whose crop has fewer than `dataset.min_box_pixels` pixels are skipped. Default: 1024.
- `target.label` selects the label of a box: its COCO category, e.g. `OR_grunt`, or its `player_color` attribute.
- Class ids index `target.classes`, in the order of the list. With `target.classes=null`, every label is a class, in alphabetical order.
- With `target.other=true`, the class `other` follows the listed classes. It holds the boxes with other labels, except `unknown`. Boxes without a class are skipped.
- All splits have the same classes. A class can have no boxes in a split.
- The number of classes sets the number of outputs of the Head.
- A sample's display name is `<screenshot stem>_<annotation id>`. CVAT can renumber annotation ids between exports.
