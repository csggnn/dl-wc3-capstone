# Data

Datasets are not committed. Tracked files: this README and `samples/`.

`samples/` holds item icons (armor, shield, sword) that `scripts/check_pretrained_imagenet.py` classifies with the pretrained ImageNet model. Source: [OSARE Weapon Icons](https://opengameart.org/content/osare-weapon-icons) by blarumyrran, CC0 (`steel_armor.png`, `buckler.png`, `longsword.png`).

Dataset layout, read by `torchvision.datasets.ImageFolder`:

```
data/
├── train/
│   ├── <unit_type>/
│   │   ├── <image>.png
│   │   └── ...
│   └── ...
├── val/
│   └── <unit_type>/...
└── test/
    └── <unit_type>/...
```

- Each `<unit_type>` folder name is one class label, e.g. `orc_grunt`.
- `train`, `val` and `test` contain the same `<unit_type>` folders.
- The number of `<unit_type>` folders equals `model.num_classes` in `src/dl_wc3_capstone/conf/config.yaml`.
