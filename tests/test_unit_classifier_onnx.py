import pathlib
import subprocess
import sys
from collections.abc import Iterator

import mlflow
import numpy as np
import PIL.Image
import pytest
import timm
import torch

from dl_wc3_capstone.unit_classifier import model_store, onnx_export, onnx_inference
from dl_wc3_capstone.unit_classifier.inference import classify
from dl_wc3_capstone.unit_classifier.onnx_inference import OnnxClassifier, preprocess
from dl_wc3_capstone.unit_classifier.transforms import build_test_transform

PREPROCESSING = {
    "input_size": (3, 32, 32),
    "interpolation": "bicubic",
    "mean": (0.5, 0.4, 0.3),
    "std": (0.5, 0.6, 0.7),
    "crop_pct": 0.9,
    "crop_mode": "center",
}
CLASSES = ["archer", "footman", "grunt"]


def noise(width: int, height: int) -> PIL.Image.Image:
    """An RGB image with different noise in each channel."""
    channels = [PIL.Image.effect_noise((width, height), sigma) for sigma in (40, 80, 120)]
    return PIL.Image.merge("RGB", channels)


@pytest.fixture(scope="module")
def model_uri(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """URI of a small classifier in a temporary MLflow store."""
    folder = tmp_path_factory.mktemp("mlflow")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{folder / 'mlflow.db'}")
    location = (folder / "artifacts").as_uri()
    experiment = mlflow.create_experiment("test", artifact_location=location)
    torch.manual_seed(0)
    model = timm.create_model("vit_tiny_patch16_224", img_size=32, num_classes=len(CLASSES))
    with mlflow.start_run(experiment_id=experiment):
        stored = model_store.StoredClassifier(model, PREPROCESSING, CLASSES, "unit_type")
        yield model_store.store(stored, name="test")
    mlflow.set_tracking_uri(previous)


@pytest.mark.parametrize("input_size", [32, 224])
@pytest.mark.parametrize(
    "size", [(50, 70), (70, 50), (64, 64), (9, 200), (300, 251), (35, 35), (248, 301)]
)
def test_preprocessing_matches_the_pytorch_transform(
    size: tuple[int, int], input_size: int
) -> None:
    settings = PREPROCESSING | {"input_size": (3, input_size, input_size)}
    image = noise(*size)
    expected = build_test_transform(settings)(image).numpy()
    actual = preprocess(image, settings)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_unsupported_preprocessing_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported preprocessing"):
        preprocess(noise(40, 40), PREPROCESSING | {"crop_mode": "squash"})


def test_exported_classifier_matches_the_stored_one(model_uri: str, tmp_path: pathlib.Path) -> None:
    stored = model_store.load(model_uri)
    path = tmp_path / "model.onnx"
    metadata = onnx_export.onnx_metadata(model_store.load_metadata(model_uri), model_uri)
    path.write_bytes(onnx_export.to_onnx(model_store.load_exported_program(model_uri), metadata))
    exported = OnnxClassifier(path)
    assert (exported.classes, exported.target) == (CLASSES, "unit_type")
    assert exported.session.get_modelmeta().custom_metadata_map["model_uri"] == model_uri
    assert onnx_export.check_outputs(stored, exported) <= onnx_export.TOLERANCE

    crops = [noise(50, 70), noise(90, 40), noise(33, 33)]
    expected = classify(stored, crops, top_k=5)
    actual = exported.classify(crops, top_k=5)
    assert [[name for name, _ in row] for row in actual] == [[s.name for s in r] for r in expected]
    np.testing.assert_allclose(
        [[p for _, p in row] for row in actual],
        [[s.probability for s in row] for row in expected],
        atol=1e-4,
    )
    assert exported.classify([]) == []

    # A model with other weights fails the comparison.
    model = timm.create_model("vit_tiny_patch16_224", img_size=32, num_classes=len(CLASSES)).eval()
    other = model_store.StoredClassifier(model, PREPROCESSING, CLASSES, "unit_type")
    with pytest.raises(ValueError, match="logits differ"):
        onnx_export.check_outputs(other, exported)


def test_inference_module_runs_without_the_package() -> None:
    """The module imports in an interpreter where the training packages are blocked."""
    code = (
        "import sys, runpy\n"
        "for name in ('torch', 'torchvision', 'timm', 'mlflow', 'hydra', 'dl_wc3_capstone'):\n"
        "    sys.modules[name] = None\n"
        "runpy.run_path(sys.argv[1])\n"
    )
    subprocess.run([sys.executable, "-c", code, onnx_inference.__file__], check=True)
