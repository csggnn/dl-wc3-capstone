# dl-wc3-capstone

Recognition of Warcraft III units in images. A pretrained ViT-S/16 Backbone from the Hugging Face Hub gets a new Head that is trained on Unit types (transfer learning). Terms are defined in `GLOSSARY.md`.

Stack: PyTorch, timm, Hydra, MLflow, ONNX.

## Development

Requirements:
- [uv](https://docs.astral.sh/uv/): Python, the project environment, pre-commit and its hooks.

One-time setup:
- `uv sync`. Installs PyTorch built for CUDA 13.0 (dependency group `cu130`). Without an NVIDIA GPU: `uv sync --no-group cu130 --group cpu`, then `uv run --no-sync <command>`.
- `uvx pre-commit install`

Commands:
- Run: `uv run dl-wc3-capstone`. Builds the model and runs one forward pass on a random batch. Hydra overrides follow the command, e.g. `uv run dl-wc3-capstone train.batch_size=4`.
- All local checks: `uvx pre-commit run --all-files`
- Tests: `uv run pytest`
- Type checker: `uv run pyright`
- Ruff fixes, then formatting:
  `uvx pre-commit run ruff-fix --hook-stage manual --all-files`,
  `uvx pre-commit run ruff-format-fix --hook-stage manual --all-files`

Layout:
- `src/dl_wc3_capstone/main.py`: entry point.
- `src/dl_wc3_capstone/conf/config.yaml`: Hydra config.
- `scripts/check_pretrained_imagenet.py`: shows the top 3 ImageNet classes of the pretrained model for each image in `data/samples/`. Run: `uv run python scripts/check_pretrained_imagenet.py`.
- `scripts/coco_to_imagefolder.py`: crops the bounding boxes of a COCO export into a classification dataset. Usage in `data/README.md`.
- `data/`: committed sample images in `data/samples/`. Datasets are stored outside the repository. Layout in `data/README.md`.
- `outputs/`, `mlruns/`: Hydra and MLflow run output, not committed.

Commit hooks report Ruff findings and change no files.

CI (`.github/workflows/ci.yml`) runs on pull requests and on pushes to `master`. Its `check` job runs the pre-commit hooks, a gitleaks scan of the committed content, the tests and the type checker, with CPU-only PyTorch. `master` accepts only pull requests that pass `check`.

Automation:
- Dependabot updates GitHub Actions, pre-commit hooks and uv packages weekly. Minor and patch updates merge automatically after CI passes.
- CodeRabbit reviews pull requests. A comment `@coderabbitai review` triggers a review.

## License

MIT. See `LICENSE`.
