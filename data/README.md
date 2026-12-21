# Data

Datasets are not committed. They are stored outside the repository, in `dl-wc3-capstone-data/datasets/`. Tracked files: this README and `samples/`.

## Samples

- `samples/*.png`: item icons (armor, shield, sword) that `scripts/check_pretrained_imagenet.py` classifies with the pretrained ImageNet model. Source: [OSARE Weapon Icons](https://opengameart.org/content/osare-weapon-icons) by blarumyrran, CC0 (`steel_armor.png`, `buckler.png`, `longsword.png`).
- `samples/coco/`: one game screenshot with 3 COCO bounding boxes (`windmill`, `castle`, `house`), in the layout of a CVAT COCO 1.0 export. `tests/test_coco_to_imagefolder.py` crops it with `scripts/coco_to_imagefolder.py`. Source: `sample.png` of [Medieval RTS](https://kenney.nl/assets/medieval-rts) by Kenney, CC0.

## Classification dataset

`scripts/coco_to_imagefolder.py` crops each COCO bounding box at native resolution into this layout, read by `torchvision.datasets.ImageFolder`:

```
<root>/
├── train/
│   ├── <unit_type>/
│   │   ├── <image stem>_<annotation id>.png
│   │   └── ...
│   └── ...
└── test/
    └── <unit_type>/...
```

- The split of a crop is the folder that holds its screenshot in the COCO export (`train/` or `test/`).
- Each `<unit_type>` folder name is one COCO category name, e.g. `OR_grunt`.
- The number of `<unit_type>` folders equals `model.num_classes` in `src/dl_wc3_capstone/conf/config.yaml`.
- The script exits with an error if `<root>` exists.

Build the WC3 tier-1 dataset from the labeled screenshots:

```
D=../dl-wc3-capstone-data/datasets
uv run python scripts/coco_to_imagefolder.py \
  --annotations $D/gameplay-screenshots/wc3_t1_screenshot_set_001/annotations/instances_default.json \
  --images $D/gameplay-screenshots/wc3_t1_screenshot_set_001 \
  --out $D/wc3_t1_screenshot_crops_001
```
