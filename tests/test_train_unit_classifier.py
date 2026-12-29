import pathlib

import matplotlib.pyplot as plt
import PIL.Image
import pytest
import torchvision.transforms.functional as tf
from hydra import compose, initialize_config_module
from omegaconf import DictConfig

from dl_wc3_capstone.train_unit_classifier import (
    Prediction,
    build_datasets,
    build_transforms,
    prediction_grid,
)

EPISODES = pathlib.Path(__file__).resolve().parent.parent / "data" / "samples" / "coco_episodes"
# Overrides that select the committed sample set.
SAMPLE = [
    f"dataset.root={EPISODES}",
    "dataset.train_folders=[episode_1,episode_3]",
    "dataset.test_folders=[episode_2]",
    "dataset.min_box_pixels=0",
]
PREPROCESSING = {"input_size": (3, 32, 32), "interpolation": "bicubic"}


def config(*overrides: str) -> DictConfig:
    with initialize_config_module(config_module="dl_wc3_capstone.conf", version_base=None):
        return compose(config_name="unit_classifier", overrides=list(overrides))


@pytest.mark.parametrize("dataset", ["blh_full_001", "t1_screenshots"])
@pytest.mark.parametrize("target", ["unit_type", "player_color"])
def test_every_config_combination_resolves(dataset: str, target: str) -> None:
    cfg = config(f"dataset={dataset}", f"target={target}")
    assert cfg.target.label == target
    assert cfg.mlflow.experiment == cfg.target.experiment
    assert cfg.dataset.annotations.startswith(cfg.data.dir)
    assert not set(cfg.dataset.train_folders) & set(cfg.dataset.test_folders)
    build_transforms(PREPROCESSING, cfg.dataset.augmentation)


def test_datasets_follow_the_unit_type_config() -> None:
    cfg = config(*SAMPLE, "target.classes=[house,castle]")
    train, test = build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)
    assert train.class_counts() == {"house": 2, "castle": 0, "other": 2}
    assert test.class_counts() == {"house": 0, "castle": 1, "other": 1}


def test_datasets_follow_the_player_color_config() -> None:
    cfg = config(*SAMPLE, "target=player_color", "target.classes=null")
    train, test = build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)
    assert train.class_counts() == {"green": 2, "neutral": 1, "red": 2}
    assert test.class_counts() == {"green": 1, "neutral": 0, "red": 1}


def test_folder_in_both_splits_is_rejected() -> None:
    cfg = config(*SAMPLE, "dataset.test_folders=[episode_1]")
    with pytest.raises(ValueError, match="episode_1"):
        build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)


def test_transforms_return_the_model_input_size() -> None:
    image = PIL.Image.new("RGB", (50, 70))
    for transform in build_transforms(PREPROCESSING, config().dataset.augmentation):
        assert transform(image).shape == (3, 32, 32)


def test_prediction_grid_limits_the_cells() -> None:
    cfg = config(*SAMPLE, "target.classes=null", "target.other=false")
    train, _ = build_datasets(cfg.dataset, cfg.target, tf.to_tensor, tf.to_tensor)
    results = [Prediction(i, 0, 0) for i in range(len(train))]
    fig = prediction_grid(results, train, cols=2, max_cells=2)
    titles = [ax.get_title().splitlines()[0] for ax in fig.axes]
    plt.close(fig)
    assert titles == [train.name(0), train.name(2)]
