"""Exports a classifier stored in MLflow to an ONNX file."""

import json
import pathlib
from typing import Any

import hydra
import mlflow
import mlflow.models as mlflow_models
import numpy as np
import onnx
import torch
from omegaconf import DictConfig

from dl_wc3_capstone.unit_classifier import model_store
from dl_wc3_capstone.unit_classifier.onnx_inference import OnnxClassifier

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
    """Compare the logits of both models on random batches of 1, 2 and 5 images.

    Returns:
        The largest absolute difference. A difference above `TOLERANCE` raises a ValueError.
    """
    generator = torch.Generator().manual_seed(0)
    largest = 0.0
    for batch_size in (1, 2, 5):
        size = (batch_size, *classifier.preprocessing["input_size"])
        # Values from -1 to 1, the range of pixels normalized with mean 0.5 and std 0.5.
        batch = torch.rand(size, generator=generator) * 2 - 1
        with torch.inference_mode():
            expected = classifier.model(batch).numpy()
        actual = exported.logits(batch.numpy())
        assert actual.shape == expected.shape
        difference = float(np.abs(actual - expected).max())
        # The negated comparison also rejects NaN.
        if not difference <= TOLERANCE:
            raise ValueError(f"PyTorch and ONNX logits differ by {difference:.2e}")
        largest = max(largest, difference)
    return largest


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

    # Store locally.
    output = pathlib.Path(cfg.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(onnx_bytes)

    # Store in the artifacts of the run that trained the model.
    run_id = mlflow_models.get_model_info(cfg.model_uri).run_id
    assert run_id is not None, f"model has no run: {cfg.model_uri}"
    mlflow.log_artifact(str(output), artifact_path="onnx", run_id=run_id)


if __name__ == "__main__":
    main()
