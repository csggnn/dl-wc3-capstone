"""Stores trained Unit classifiers in MLflow and loads them."""

import pathlib
from dataclasses import dataclass
from typing import Any

import mlflow.artifacts as mlflow_artifacts
import mlflow.models as mlflow_models
import mlflow.pytorch as mlflow_pytorch
import torch


@dataclass(frozen=True)
class StoredClassifier:
    """A classifier with the data required to run it.

    `preprocessing` holds the input settings from timm's `resolve_data_config`.
    `classes` holds the class names in class id order.
    `target` is the predicted label: `unit_type` or `player_color`.
    """

    model: torch.nn.Module
    preprocessing: dict[str, Any]
    classes: list[str]
    target: str


def store(stored: StoredClassifier, name: str) -> str:
    """Log a classifier to the active run and return its MLflow URI. Moves the model to the CPU.

    Models can share a `name`. The URI is unique.
    """
    # The saved format (pt2) records the model's computation by running it on `input_example`.
    # The batch size of the saved model is variable when the example has more than one image.
    model = stored.model.cpu().eval()
    example = torch.zeros(2, *stored.preprocessing["input_size"]).numpy()
    # MLflow's check of the example loads the model on the GPU when there is one,
    # which a model saved from the CPU does not support. The check is skipped.
    # Without `pip_requirements`, MLflow takes them from `uv export`, which lists the CUDA build of
    # PyTorch. This fails when the CPU build is installed.
    info = mlflow_pytorch.log_model(
        model,
        name=name,
        input_example=example,
        validate_serving_input=False,
        pip_requirements=mlflow_pytorch.get_default_pip_requirements(),
        metadata={
            "preprocessing": stored.preprocessing,
            "classes": stored.classes,
            "target": stored.target,
        },
    )
    return info.model_uri


def load_metadata(model_uri: str) -> dict[str, Any]:
    """Load the `preprocessing`, `classes` and `target` of a stored classifier.

    Sequences in `preprocessing` are lists.
    """
    metadata = mlflow_models.get_model_info(model_uri).metadata
    assert metadata is not None, f"model has no metadata: {model_uri}"
    return metadata


def load(model_uri: str) -> StoredClassifier:
    """Load a classifier from MLflow. The model runs on the CPU.

    Sequences in `preprocessing` are lists.
    """
    metadata = load_metadata(model_uri)
    model = mlflow_pytorch.load_model(model_uri)
    return StoredClassifier(
        model=model,
        preprocessing=metadata["preprocessing"],
        classes=metadata["classes"],
        target=metadata["target"],
    )


def load_exported_program(model_uri: str) -> torch.export.ExportedProgram:
    """Load the `torch.export` graph and weights of a stored classifier.

    Converters to other formats, such as ONNX, take this as input.
    """
    folder = mlflow_artifacts.download_artifacts(artifact_uri=model_uri)
    # `torch.export.load` can run code from the file. MLflow's loader rejects such files. It takes
    # the folder of the file from `model_data`, so the same file is checked and loaded.
    mlflow_pytorch.load_model(folder)
    model_data = mlflow_models.get_model_info(folder).flavors["pytorch"]["model_data"]
    return torch.export.load(pathlib.Path(folder) / model_data / "model.pt2")
