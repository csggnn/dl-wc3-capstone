# dl-wc3-capstone

## Development

Requirements:
- [uv](https://docs.astral.sh/uv/): Python, the project environment, pre-commit and its hooks.

One-time setup:
- `uv sync`
- `uvx pre-commit install`

Commands:
- All local checks: `uvx pre-commit run --all-files`
- Tests: `uv run pytest`
- Type checker: `uv run pyright`
- Ruff fixes, then formatting:
  `uvx pre-commit run ruff-fix --hook-stage manual --all-files`,
  `uvx pre-commit run ruff-format-fix --hook-stage manual --all-files`

Commit hooks report Ruff findings and change no files.

CI (`.github/workflows/ci.yml`) runs on pull requests and on pushes to `master`. Its `check` job runs the pre-commit hooks, a gitleaks scan of the committed content, the tests and the type checker. `master` accepts only pull requests that pass `check`.

Automation:
- Dependabot updates GitHub Actions, pre-commit hooks and uv packages weekly. Minor and patch updates merge automatically after CI passes.
- CodeRabbit reviews pull requests. A comment `@coderabbitai review` triggers a review.

## License

MIT. See `LICENSE`.
