## Development
<!-- setup-repo:start (rewritten by setup-repo sync) -->
- Checks: `uvx pre-commit run --all-files`.
- Commit hooks report Ruff findings and change nothing. Fixes: `uvx pre-commit run ruff-fix --hook-stage manual --all-files`, then `ruff-format-fix`.
- `master` accepts only pull requests that pass the `check` CI job.
<!-- setup-repo:end -->
- Tests: `uv run pytest`. Types: `uv run pyright`.
- When commands, hooks or CI change, update the lines above this one and the Development docs.
