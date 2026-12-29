"""Compare the test F1 of MLflow runs on the classes that all of them have.

Run: `uv run python scripts/compare_runs.py <run id> <run id> ...`. Needs the MLflow server.
The runs must have the same test set. The class `other` is left out: its content depends on the
classes of the run.
"""

import sys

import mlflow
import mlflow.artifacts
from hydra import compose, initialize_config_module

from dl_wc3_capstone import evaluation
from dl_wc3_capstone.data import OTHER

run_ids = sys.argv[1:]
if len(run_ids) < 2:
    sys.exit(__doc__)

with initialize_config_module(config_module="dl_wc3_capstone.conf", version_base=None):
    cfg = compose(config_name="base")
mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)

runs = []
for run_id in run_ids:
    text = mlflow.artifacts.load_text(f"runs:/{run_id}/test_class_metrics.csv")
    runs.append({r.name: r for r in evaluation.read_metrics_csv(text)})
    print(f"run {len(runs)}: {mlflow.get_run(run_id).info.run_name} ({run_id})")

shared = [name for name in runs[0] if name != OTHER and all(name in run for run in runs)]
for name in shared:
    if len({run[name].samples for run in runs}) > 1:
        sys.exit(f"different test sets: the number of samples of {name} differs")

columns = "".join(f"{f'run {i}':>8}" for i in range(1, len(runs) + 1))
print(f"\n{'F1 per class':<24}{'samples':>8}{columns}")
for name in shared:
    cells = "".join(f"{run[name].f1:>8.3f}" for run in runs)
    print(f"{name:<24}{runs[0][name].samples:>8}{cells}")
means = "".join(f"{evaluation.mean_f1([run[name] for name in shared]):>8.3f}" for run in runs)
print(f"{'mean':<24}{'':>8}{means}")
