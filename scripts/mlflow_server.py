"""Start the MLflow tracking server at `mlflow.tracking_uri`.

The server stores runs in `<data.dir>/mlflow/`. Arguments are Hydra overrides, e.g.
`uv run python scripts/mlflow_server.py data.dir=/other/data`.
"""

import os
import pathlib
import sys
import urllib.parse

from hydra import compose, initialize_config_module

with initialize_config_module(config_module="dl_wc3_capstone.conf", version_base=None):
    cfg = compose(config_name="config", overrides=sys.argv[1:])

store_dir = pathlib.Path(cfg.data.dir).resolve() / "mlflow"
store_dir.mkdir(parents=True, exist_ok=True)

uri = urllib.parse.urlsplit(cfg.mlflow.tracking_uri)
assert uri.hostname and uri.port, f"tracking_uri needs a host and a port: {uri.geturl()}"

args = [sys.executable, "-m", "mlflow", "server"]
args += ["--host", uri.hostname, "--port", str(uri.port)]
args += ["--backend-store-uri", f"sqlite:///{store_dir / 'mlflow.db'}"]
args += ["--artifacts-destination", str(store_dir / "artifacts")]
print(" ".join(args))
os.execv(sys.executable, args)
