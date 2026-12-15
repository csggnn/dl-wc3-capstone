# Data

Datasets are not committed. Only this file is tracked.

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
