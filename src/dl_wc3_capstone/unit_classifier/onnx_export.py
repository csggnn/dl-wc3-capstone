"""Exports a classifier stored in MLflow to an ONNX file."""

import json
import pathlib
import tempfile
from typing import Any

import hydra
import mlflow
import mlflow.models as mlflow_models
import numpy as np
import onnx
import PIL.Image
import torch
from omegaconf import DictConfig

from dl_wc3_capstone.unit_classifier import model_store
from dl_wc3_capstone.unit_classifier.onnx_inference import OnnxClassifier, preprocess
from dl_wc3_capstone.unit_classifier.transforms import build_test_transform

# Largest accepted difference between a PyTorch and an ONNX Runtime logit.
TOLERANCE = 1e-3


def onnx_metadata(metadata: dict[str, Any], model_uri: str) -> dict[str, str]:
    """Build the ONNX metadata read by `OnnxClassifier`.

    `classes` and `preprocessing` are JSON.

    Args:
        metadata: The result of `model_store.load_metadata`.
        model_uri: MLflow URI of the source model.
    """
    return {
        "classes": json.dumps(metadata["classes"]),
        "target": metadata["target"],
        "preprocessing": json.dumps(metadata["preprocessing"]),
        "model_uri": model_uri,
    }


def to_onnx(exported_program: torch.export.ExportedProgram, metadata: dict[str, str]) -> bytes:
    """Convert a program to the content of an ONNX file.

    The input `crops` is a batch of preprocessed crops. The output is `logits`.
    """
    # The program is already traced, so the export takes no example input.
    onnx_program = torch.onnx.export(
        exported_program, args=(), input_names=["crops"], output_names=["logits"], dynamo=True
    )
    assert onnx_program is not None
    model = onnx_program.model_proto
    onnx.helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def check_outputs(classifier: model_store.StoredClassifier, exported: OnnxClassifier) -> float:
    """Compare the logits of both models on batches of 1, 2 and 5 crops of random pixels.

    Each model gets the crops from its own preprocessing.

    Returns:
        The largest absolute difference. A difference above `TOLERANCE` or preprocessing that
        `OnnxClassifier` does not support raises a ValueError.
    """
    transform = build_test_transform(classifier.preprocessing)
    generator = np.random.default_rng(0)
    largest = 0.0
    for batch_size in (1, 2, 5):
        crops = []
        for _ in range(batch_size):
            height, width = generator.integers(20, 300, size=2)
            pixels = generator.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            crops.append(PIL.Image.fromarray(pixels))
        with torch.inference_mode():
            expected = classifier.model(torch.stack([transform(crop) for crop in crops])).numpy()
        actual = exported.logits(
            np.stack([preprocess(crop, exported.preprocessing) for crop in crops])
        )
        assert actual.shape == expected.shape
        difference = float(np.abs(actual - expected).max())
        # The negated comparison also rejects NaN.
        if not difference <= TOLERANCE:
            raise ValueError(f"PyTorch and ONNX logits differ by {difference:.2e}")
        largest = max(largest, difference)
    return largest


def publish(onnx_bytes: bytes, output: pathlib.Path, model_uri: str) -> None:
    """Upload an ONNX file to the run that trained the model, then write it to `output`.

    The upload reads a private copy, so a simultaneous export to the same `output` does not change
    the uploaded file. `output` is replaced in one step.
    """
    run_id = mlflow_models.get_model_info(model_uri).run_id
    assert run_id is not None, f"model has no run: {model_uri}"
    output.parent.mkdir(parents=True, exist_ok=True)
    # A folder next to `output` is on the same file system, as `replace` requires.
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        private = pathlib.Path(folder) / output.name
        private.write_bytes(onnx_bytes)
        mlflow.log_artifact(str(private), artifact_path="onnx", run_id=run_id)
        private.replace(output)


@hydra.main(version_base=None, config_path="../conf", config_name="unit_classifier_onnx_export")
def main(cfg: DictConfig) -> None:
    """Export a stored model to a local ONNX file and to the artifacts of its training run."""
    # Applies to all later MLflow calls in the process.
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)

    # Export.
    exported_program = model_store.load_exported_program(cfg.model_uri)
    metadata = model_store.load_metadata(cfg.model_uri)
    onnx_bytes = to_onnx(exported_program, onnx_metadata(metadata, cfg.model_uri))

    # Verify before anything is stored.
    classifier = model_store.load(cfg.model_uri)
    difference = check_outputs(classifier, OnnxClassifier(onnx_bytes))
    print(f"largest logit difference to PyTorch: {difference:.2e}")

    publish(onnx_bytes, pathlib.Path(cfg.output), cfg.model_uri)


if __name__ == "__main__":
    main()
