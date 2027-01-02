## Development
<!-- setup-repo:start (rewritten by setup-repo sync) -->
- Checks: `uvx pre-commit run --all-files`.
- Commit hooks report Ruff findings and change nothing. Fixes: `uvx pre-commit run ruff-fix --hook-stage manual --all-files`, then `ruff-format-fix`.
- `master` accepts only pull requests that pass the `check` CI job.
<!-- setup-repo:end -->
- Run: `uv run train-unit-classifier`. Inference: `uv run run-unit-classifier model_uri=<uri> image=<path>`. ONNX export: `uv run export-unit-classifier model_uri=<uri>`. MLflow server: `uv run python scripts/mlflow_server.py`. Compare runs: `uv run python scripts/compare_runs.py <run id> <run id>`. Tests: `uv run pytest`. Types: `uv run pyright`.
- `uv sync` installs CUDA PyTorch (group `cu130`). CI uses `uv sync --locked --no-group cu130 --group cpu` and `uv run --no-sync`.
- When commands, hooks or CI change, update the lines above this one and the Development docs.
