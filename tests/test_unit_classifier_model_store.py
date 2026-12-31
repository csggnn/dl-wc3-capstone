import pathlib
from collections.abc import Iterator

import mlflow
import PIL.Image
import pytest
import timm
import torch

from dl_wc3_capstone.unit_classifier import model_store
from dl_wc3_capstone.unit_classifier.model_store import StoredClassifier
from dl_wc3_capstone.unit_classifier.transforms import build_test_transform

PREPROCESSING = {
    "input_size": (3, 32, 32),
    "interpolation": "bicubic",
    "mean": (0.5, 0.4, 0.3),
    "std": (0.5, 0.6, 0.7),
    "crop_pct": 0.9,
    "crop_mode": "center",
}


@pytest.fixture
def mlflow_run(tmp_path: pathlib.Path) -> Iterator[None]:
    """An active run in a temporary MLflow store."""
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    location = (tmp_path / "artifacts").as_uri()
    experiment = mlflow.create_experiment("test", artifact_location=location)
    with mlflow.start_run(experiment_id=experiment):
        yield
    mlflow.set_tracking_uri(previous)


@pytest.mark.usefixtures("mlflow_run")
def test_loaded_classifier_matches_the_stored_one() -> None:
    torch.manual_seed(0)
    model = timm.create_model("vit_tiny_patch16_224", img_size=32, num_classes=3).eval()
    classes = ["archer", "footman", "grunt"]
    uri = model_store.store(
        StoredClassifier(model, PREPROCESSING, classes, "unit_type"), name="test"
    )
    loaded = model_store.load(uri)
    assert (loaded.classes, loaded.target) == (classes, "unit_type")

    image = PIL.Image.effect_noise((50, 70), 80).convert("RGB")
    expected = build_test_transform(PREPROCESSING)(image)
    torch.testing.assert_close(build_test_transform(loaded.preprocessing)(image), expected)
    for batch_size in (1, 2, 5):
        batch = torch.stack([expected] * batch_size)
        with torch.inference_mode():
            torch.testing.assert_close(loaded.model(batch), model(batch), atol=1e-4, rtol=1e-3)
