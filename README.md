# dl-wc3-capstone

Recognition of Warcraft III units in images. A pretrained ViT-S/16 Backbone from the Hugging Face Hub gets a new Head that is trained on Unit types (transfer learning). Terms are defined in `GLOSSARY.md`.

Stack: PyTorch, timm, Hydra, MLflow, ONNX.

## Development

Requirements:
- [uv](https://docs.astral.sh/uv/): Python, the project environment, pre-commit and its hooks.

One-time setup:
- `uv sync`. Installs PyTorch built for CUDA 13.0 (dependency group `cu130`). Without an NVIDIA GPU: `uv sync --no-group cu130 --group cpu`, then `uv run --no-sync <command>`.
- `uvx pre-commit install`
- Data folder: `~/Projects/dl-wc3-capstone-data/`, outside the repository. `WC3_DATA_DIR` or `data.dir=<path>` selects another folder. Layout in `data/README.md`.

Commands:
- Run: `uv run train-unit-classifier`. Trains the Head on the Unit crops of the training folders, evaluates on the validation folders after each epoch, and logs the run to MLflow. Needs the MLflow server. `evaluate_test=true` also evaluates on the test folders, once, after the last epoch. Settings are in `src/dl_wc3_capstone/conf/unit_classifier.yaml`. `dataset=<name>` and `target=<name>` select a file in `conf/dataset/` and `conf/target/`, e.g. `target=unit_type_16`. The default dataset is `blh_full_002`. The command for the Tier 1 screenshots is in `conf/dataset/t1_screenshots.yaml`. Hydra overrides follow the command, e.g. `uv run train-unit-classifier train.epochs=10 mlflow.log_model=true`.
- Inference: `uv run run-unit-classifier model_uri=models:/m-<id> image=<path>`. Prints the most probable classes of an image. `'boxes=[[x,y,w,h],...]'` classifies crops of the image. Runs on the CPU. Training prints the URI of the model when `mlflow.log_model=true`. Needs the MLflow server. Settings are in `src/dl_wc3_capstone/conf/unit_classifier_inference.yaml`.
- ONNX export: `uv run export-unit-classifier model_uri=models:/m-<id>`. Writes `outputs/onnx/unit_classifier.onnx`, or the path in `output=<path>`. Compares the outputs with PyTorch before it writes the file. Uploads the file to the `onnx` folder in the artifacts of the run that trained the model. Needs the MLflow server. Settings are in `src/dl_wc3_capstone/conf/unit_classifier_onnx_export.yaml`.
- MLflow server: `uv run python scripts/mlflow_server.py`. One server for all worktrees, at `mlflow.tracking_uri` (http://localhost:5000). Stores runs in `<data folder>/mlflow/`.
- Compare runs: `uv run python scripts/compare_runs.py <run id> <run id>`. Prints the validation F1 of each class that the runs share, and the mean. `--split test` selects the test F1 of runs with `evaluate_test=true`. The class `other` is left out. The runs must have the same samples in the split. Needs the MLflow server.
- All local checks: `uvx pre-commit run --all-files`
- Tests: `uv run pytest`
- Type checker: `uv run pyright`
- Ruff fixes, then formatting:
  `uvx pre-commit run ruff-fix --hook-stage manual --all-files`,
  `uvx pre-commit run ruff-format-fix --hook-stage manual --all-files`

Layout:
- `src/dl_wc3_capstone/unit_classifier/training.py`: entry point of training.
- `src/dl_wc3_capstone/unit_classifier/inference.py`: entry point of inference.
- `src/dl_wc3_capstone/unit_classifier/model_store.py`: stores classifiers in MLflow and loads them.
- `src/dl_wc3_capstone/unit_classifier/onnx_export.py`: entry point of the ONNX export.
- `src/dl_wc3_capstone/unit_classifier/onnx_inference.py`: classifies Unit crops with the ONNX file. See "ONNX inference in an application".
- `src/dl_wc3_capstone/conf/base.yaml`: Hydra config shared by all models and the MLflow server.
- `src/dl_wc3_capstone/conf/unit_classifier.yaml`: Hydra config of the Unit classifier. `conf/dataset/` holds the datasets with their split, `conf/target/` the labels to predict and their classes.
- `src/dl_wc3_capstone/conf/unit_classifier_inference.yaml`: Hydra config of Unit classifier inference. `model_uri` selects the stored model.
- `src/dl_wc3_capstone/conf/unit_classifier_onnx_export.yaml`: Hydra config of the ONNX export.
- `scripts/mlflow_server.py`: starts the MLflow server with settings from the Hydra config.
- `scripts/check_pretrained_imagenet.py`: shows the top 3 ImageNet classes of the pretrained model for each image in `data/samples/`. Run: `uv run python scripts/check_pretrained_imagenet.py`.
- `claude_labeler/`: labels Unit boxes, types and player colors from health bars, with SAM 2.1 and Claude. Procedure in `claude_labeler/README.md`.
- `experiments/`: approaches that were tried, with their results in `experiments/README.md`.
- `data/`: committed sample images in `data/samples/`, and the layout of the data folder in `data/README.md`.
- `outputs/`: Hydra run output, not committed.

Commit hooks report Ruff findings and change no files.

CI (`.github/workflows/ci.yml`) runs on pull requests and on pushes to `master`. Its `check` job runs the pre-commit hooks, a gitleaks scan of the committed content, the tests and the type checker, with CPU-only PyTorch. `master` accepts only pull requests that pass `check`.

Automation:
- Dependabot updates GitHub Actions, pre-commit hooks and uv packages weekly. Minor and patch updates merge automatically after CI passes.
- CodeRabbit reviews pull requests. A comment `@coderabbitai review` triggers a review.

## ONNX inference in an application

An application needs the ONNX file, a copy of `src/dl_wc3_capstone/unit_classifier/onnx_inference.py` and the packages `onnxruntime`, `numpy` and `Pillow`. It works on Linux and Windows without PyTorch.

```python
from onnx_inference import OnnxClassifier

classifier = OnnxClassifier("unit_classifier.onnx")
classifier.classify(crops, top_k=3)  # [[(class name, probability), ...], ...], one list per crop
```

- `crops` are PIL images, one per Unit. Training crops cover every pixel that the Unit's bounding box touches.
- The ONNX file holds the class names and the preprocessing settings in its metadata. `OnnxClassifier` resizes, crops and normalizes the images with these settings.

## License

MIT. See `LICENSE`. The MegaGlest images in `experiments/` are licensed under CC BY-SA 3.0. Credits are in `experiments/README.md`.

### Warcraft III images

The repository contains no Warcraft III images. Screenshots show artwork owned by Blizzard Entertainment, and the MIT license cannot cover them. Screenshots taken from videos can also involve the rights of the video's creator. The datasets are kept in the local data folder and are not distributed. Committed example images come from sources with a free license.
