import pathlib
import sys
from typing import Any

import PIL.Image
import pytest
import torch
import torchvision.transforms.functional as tf
from hydra import compose, initialize_config_module
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from dl_wc3_capstone.data import UnitDataSet
from dl_wc3_capstone.evaluation import Prediction
from dl_wc3_capstone.unit_classifier import training
from dl_wc3_capstone.unit_classifier.training import (
    build_datasets,
    build_transforms,
    evaluate,
    train_epoch,
)

EPISODES = pathlib.Path(__file__).resolve().parent.parent / "data" / "samples" / "coco_episodes"
# Overrides that select the committed sample set.
SAMPLE = [
    f"dataset.root={EPISODES}",
    "dataset.train_folders=[episode_1,episode_3]",
    "dataset.valid_folders=[episode_2]",
    "dataset.test_folders=[episode_4]",
    "dataset.min_box_pixels=0",
]
PREPROCESSING = {"input_size": (3, 32, 32), "interpolation": "bicubic"}


class SmallModel(torch.nn.Module):
    """Replacement for the pretrained model: a linear Head on the mean color."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.head = torch.nn.Linear(3, num_classes)

    def get_classifier(self) -> torch.nn.Module:
        return self.head

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(images.mean(dim=(2, 3)))


def config(*overrides: str) -> DictConfig:
    with initialize_config_module(config_module="dl_wc3_capstone.conf", version_base=None):
        return compose(config_name="unit_classifier", overrides=list(overrides))


@pytest.mark.parametrize("dataset", ["blh_full_001", "blh_full_002", "t1_screenshots"])
@pytest.mark.parametrize(
    ("target", "label"),
    [
        ("unit_type_34", "unit_type"),
        ("unit_type_16", "unit_type"),
        ("player_color", "player_color"),
    ],
)
def test_every_config_combination_resolves(dataset: str, target: str, label: str) -> None:
    cfg = config(f"dataset={dataset}", f"target={target}")
    assert cfg.target.label == label
    assert cfg.mlflow.experiment == cfg.target.experiment
    assert cfg.dataset.annotations.startswith(cfg.data.dir)
    assert cfg.dataset.valid_folders
    assert cfg.evaluate_test is False
    build_transforms(PREPROCESSING, cfg.dataset.augmentation)


def test_datasets_follow_the_unit_type_config() -> None:
    cfg = config(*SAMPLE, "target.classes=[house,castle]")
    datasets = build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)
    assert datasets["train"].class_counts() == {"house": 2, "castle": 0, "other": 2}
    assert datasets["valid"].class_counts() == {"house": 0, "castle": 1, "other": 1}


def test_datasets_follow_the_player_color_config() -> None:
    cfg = config(*SAMPLE, "target=player_color", "target.classes=null")
    datasets = build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)
    assert datasets["train"].class_counts() == {"green": 2, "neutral": 1, "red": 2}
    assert datasets["valid"].class_counts() == {"green": 1, "neutral": 0, "red": 1}


def test_test_dataset_is_built_on_request() -> None:
    cfg = config(
        *SAMPLE,
        "dataset.train_folders=[episode_1]",
        "dataset.test_folders=[episode_3]",
        "target.classes=[house]",
    )
    arguments = (cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)
    assert list(build_datasets(*arguments)) == ["train", "valid"]
    assert list(build_datasets(*arguments, include_test=True)) == ["train", "valid", "test"]


@pytest.mark.parametrize(
    "override", ["dataset.valid_folders=[episode_1]", "dataset.test_folders=[episode_1]"]
)
def test_folder_in_two_splits_is_rejected(override: str) -> None:
    cfg = config(*SAMPLE, override)
    with pytest.raises(ValueError, match="episode_1"):
        build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)


def test_requested_split_without_folders_is_rejected() -> None:
    cfg = config(*SAMPLE, "dataset.test_folders=[]", "target.classes=[house]")
    build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)
    with pytest.raises(ValueError, match="test"):
        build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor, include_test=True)


def test_requested_split_without_boxes_is_rejected() -> None:
    # The test folder of the sample set, episode_4, has no boxes.
    cfg = config(*SAMPLE, "target.classes=[house]")
    build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)
    with pytest.raises(ValueError, match=r"without samples: \['test'\]"):
        build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor, include_test=True)


@pytest.mark.parametrize(
    ("overrides", "splits"),
    [
        (["target.classes=[house]", "target.other=false"], r"\['valid'\]"),
        (["target.classes=[house]", "dataset.min_box_pixels=1000000000"], r"\['train', 'valid'\]"),
    ],
)
def test_split_with_all_boxes_filtered_out_is_rejected(overrides: list[str], splits: str) -> None:
    cfg = config(*SAMPLE, *overrides)
    with pytest.raises(ValueError, match=f"without samples: {splits}"):
        build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)


def test_transforms_return_the_model_input_size() -> None:
    image = PIL.Image.new("RGB", (50, 70))
    for transform in build_transforms(PREPROCESSING, config().dataset.augmentation):
        assert transform(image).shape == (3, 32, 32)


@pytest.mark.parametrize("evaluate_test", [False, True])
def test_test_split_is_evaluated_once_after_the_last_epoch(
    evaluate_test: bool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def small_model(name: str, num_classes: int) -> torch.nn.Module:
        return SmallModel(num_classes)

    datasets: dict[str, UnitDataSet] = {}
    # Splits in the order of their use, for training and for evaluation.
    used: list[tuple[str, str]] = []

    def record(use: str, loader: DataLoader) -> None:
        used.extend((use, split) for split, built in datasets.items() if built is loader.dataset)

    def recording_build_datasets(*args: Any, **kwargs: Any) -> dict[str, UnitDataSet]:
        datasets.update(build_datasets(*args, **kwargs))
        return datasets

    def recording_train_epoch(
        model: torch.nn.Module, loader: DataLoader, *args: Any
    ) -> tuple[float, float]:
        record("train", loader)
        return train_epoch(model, loader, *args)

    def recording_evaluate(
        model: torch.nn.Module,
        loader: DataLoader,
        loss_fn: torch.nn.Module,
        device: torch.device,
    ) -> tuple[float, list[Prediction]]:
        record("evaluate", loader)
        return evaluate(model, loader, loss_fn, device)

    logged: list[tuple[int, set[str]]] = []
    monkeypatch.setattr(training, "build_head_classifier", small_model)
    monkeypatch.setattr(training, "build_datasets", recording_build_datasets)
    monkeypatch.setattr(training, "train_epoch", recording_train_epoch)
    monkeypatch.setattr(training, "evaluate", recording_evaluate)
    monkeypatch.setattr(
        training.mlflow, "log_metrics", lambda m, step: logged.append((step, set(m)))
    )
    overrides = [
        *SAMPLE,
        "dataset.train_folders=[episode_1]",
        "dataset.test_folders=[episode_3]",
        f"mlflow.tracking_uri=sqlite:///{tmp_path}/mlflow.db",
        f"hydra.run.dir={tmp_path}",
        "target.classes=null",
        "target.other=false",
        "device=cpu",
        "train.epochs=3",
        "train.num_workers=0",
        f"evaluate_test={str(evaluate_test).lower()}",
    ]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", *overrides])
    training.main()

    epoch = [("train", "train"), ("evaluate", "valid")]
    assert used == epoch * 3 + [("evaluate", "test")] * evaluate_test
    assert [step for step, _ in logged] == [0, 1, 2] + [2] * evaluate_test
    test_steps = [
        i for i, (_, names) in enumerate(logged) if any(n.startswith("test_") for n in names)
    ]
    assert test_steps == ([3] if evaluate_test else [])
