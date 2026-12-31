"""Trains the Head to classify Unit crops by Unit type or player color, and logs to MLflow."""

import pathlib
import subprocess
from collections import Counter
from collections.abc import Iterable
from typing import Any

import hydra
import matplotlib.pyplot as plt
import mlflow
import timm
import timm.data
import torch
import torch.optim
import torch.utils.data as t_data
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from timm.data.config import resolve_data_config
from torchvision.transforms import Compose

from dl_wc3_capstone import evaluation
from dl_wc3_capstone.data import UnitDataSet
from dl_wc3_capstone.unit_classifier import model_store
from dl_wc3_capstone.unit_classifier.transforms import Transform, build_test_transform


def flatten(tree: object, prefix: str = "") -> dict[str, object]:
    """Flatten nested dicts into one dict with dotted keys.

    Example: {"a": {"b": 1}} -> {"a.b": 1}.

    Args:
        tree: Nested dicts. A value that is not a dict maps to {prefix: tree}.
        prefix: Dotted key of `tree` within the outer dict. Empty at the top level.
    """
    if not isinstance(tree, dict):
        return {prefix: tree}
    flat: dict[str, object] = {}
    for key, value in tree.items():
        flat |= flatten(value, f"{prefix}.{key}" if prefix else str(key))
    return flat


def build_transforms(
    preprocessing: dict[str, Any], augmentation: DictConfig
) -> tuple[Transform, Transform]:
    """Build the functions that turn a Unit crop into an input tensor of the model.

    Args:
        preprocessing: Input settings of the pretrained model, from timm's
            `resolve_data_config`
        augmentation: Limits of the random changes, `dataset.augmentation` in the config.

    Returns:
        The training transform and the evaluation transform.
    """
    train_transform = timm.data.transforms_factory.create_transform(
        **preprocessing,
        is_training=True,
        scale=tuple(augmentation.scale),
        ratio=tuple(augmentation.ratio),
        hflip=augmentation.hflip,
        color_jitter=tuple(augmentation.color_jitter),
    )
    # The return type of `create_transform` depends on its arguments.
    assert isinstance(train_transform, Compose)
    return train_transform, build_test_transform(preprocessing)


def build_datasets(
    dataset: DictConfig,
    target: DictConfig,
    train_transform: Transform,
    eval_transform: Transform,
    *,
    include_test: bool = False,
) -> dict[str, UnitDataSet]:
    """Build the datasets `train` and `valid`, and with `include_test` also `test`.

    Args:
        dataset: Images, annotations and split, `dataset` in the config.
        target: Label to predict and its classes, `target` in the config.
        train_transform: Transform of the training crops.
        eval_transform: Transform of the validation and test crops.
        include_test: Build the test dataset. Requires test folders in `dataset`.

    Returns:
        The datasets by split name. Each has at least one sample.
    """
    folders = {
        "train": list(dataset.train_folders),
        "valid": list(dataset.valid_folders),
        "test": list(dataset.test_folders),
    }
    uses = Counter(name for names in folders.values() for name in set(names))
    if shared := sorted(name for name, count in uses.items() if count > 1):
        raise ValueError(f"folders in more than one split: {shared}")
    splits = ["train", "valid", "test"] if include_test else ["train", "valid"]
    if empty := [split for split in splits if not folders[split]]:
        raise ValueError(f"splits without folders: {empty}")

    def build(folders: list[str], transform: Transform) -> UnitDataSet:
        return UnitDataSet(
            pathlib.Path(dataset.annotations),
            pathlib.Path(dataset.root),
            folders,
            transform,
            target=target.label,
            classes=None if target.classes is None else list(target.classes),
            other=target.other,
            min_box_pixels=dataset.min_box_pixels,
        )

    transforms = {"train": train_transform, "valid": eval_transform, "test": eval_transform}
    datasets = {split: build(folders[split], transforms[split]) for split in splits}
    if empty := [split for split, built in datasets.items() if not len(built)]:
        raise ValueError(
            f"splits without samples: {empty}. Their folders have no box with a selected class "
            f"and at least {dataset.min_box_pixels} pixels"
        )
    return datasets


def build_head_classifier(name: str, num_classes: int) -> timm.models.VisionTransformer:
    """Build a pretrained model with a new Head and a frozen Backbone.

    Args:
        name: timm name of a VisionTransformer with pretrained weights.
        num_classes: Number of outputs of the Head.

    Returns:
        The model on the CPU. The parameters of the Head are the ones with `requires_grad`.
    """
    # `num_classes` replaces the pretrained Head with a randomly initialised one.
    model = timm.create_model(name, pretrained=True, num_classes=num_classes)
    assert isinstance(model, timm.models.VisionTransformer)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True
    # eval() and train() do not change requires_grad.
    return model


def print_class_counts(title: str, counts: dict[str, dict[str, int]]) -> None:
    """Print a table of the samples of each class in each split, with a row of totals.

    Args:
        title: Line above the table.
        counts: Samples per class name, for each split. All splits have the same classes.
    """
    names = list(next(iter(counts.values())))
    width = max(len(name) for name in [*names, "class", "total"])

    def line(name: str, cells: Iterable[object], note: str = "") -> str:
        return f"{name:<{width}}" + "".join(f"{cell!s:>8}" for cell in cells) + note

    header = line("class", counts)
    rule = "-" * len(header)
    print(f"\n{title}", rule, header, rule, sep="\n")
    for name in names:
        empty = [split for split, samples in counts.items() if not samples[name]]
        note = f"  no {' or '.join(empty)} samples" if empty else ""
        print(line(name, (samples[name] for samples in counts.values()), note))
    print(rule, line("total", (sum(samples.values()) for samples in counts.values())), "", sep="\n")


def train_epoch(
    model: torch.nn.Module,
    loader: t_data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train for one epoch. Returns the mean loss and the accuracy."""
    model.train()
    loss_sum = 0.0
    correct = 0
    seen = 0
    for images, lab_ids, _ in loader:
        images = images.to(device)
        lab_ids = lab_ids.to(device)
        logits = model(images)
        loss = loss_fn(logits, lab_ids)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(lab_ids)
        correct += (logits.argmax(dim=1) == lab_ids).sum().item()
        seen += len(lab_ids)
    return loss_sum / seen, correct / seen


def evaluate(
    model: torch.nn.Module,
    loader: t_data.DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> tuple[float, list[evaluation.Prediction]]:
    """Returns the mean loss and one prediction per sample, in the order of `loader`."""
    model.eval()
    loss_sum = 0.0
    results: list[evaluation.Prediction] = []
    with torch.no_grad():
        for images, lab_ids, indices in loader:
            images = images.to(device)
            lab_ids = lab_ids.to(device)
            logits = model(images)
            loss_sum += loss_fn(logits, lab_ids).item() * len(lab_ids)
            preds = logits.argmax(dim=1)
            rows = zip(indices.tolist(), lab_ids.tolist(), preds.tolist(), strict=True)
            results += [evaluation.Prediction(*row) for row in rows]
    return loss_sum / len(results), results


def split_metrics(
    split: str, loss: float, results: list[evaluation.Prediction], classes: list[str]
) -> dict[str, float]:
    """Metrics of the predictions on one split. The names start with `<split>_`."""
    matrix = evaluation.confusion_matrix(results, len(classes))
    return {
        f"{split}_loss": loss,
        f"{split}_acc": evaluation.accuracy(matrix),
        f"{split}_balanced_acc": evaluation.balanced_accuracy(matrix),
        f"{split}_mean_f1": evaluation.mean_f1(evaluation.class_metrics(matrix, classes)),
    }


def format_metrics(metrics: dict[str, float]) -> str:
    """Metrics on one line, with 3 decimals."""
    return ", ".join(f"{k} {v:.3f}" for k, v in metrics.items())


def git_tags() -> dict[str, str]:
    """MLflow tags with the commit of the code. Empty outside a git repository.

    The tag `git.uncommitted_changes` is `true` when the working tree differs from the commit.
    """

    def git(*args: str) -> str:
        command = ["git", "-C", str(pathlib.Path(__file__).parent), *args]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit, changes = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return {}
    return {
        "mlflow.source.git.commit": commit,
        "git.uncommitted_changes": str(bool(changes)).lower(),
    }


def log_grids(split: str, results: list[evaluation.Prediction], dataset: UnitDataSet) -> None:
    """Log prediction grids to the active run. File names start with `split`."""
    mistakes = [r for r in results if r.true_id != r.pred_id]
    print(f"{split} mistakes: {len(mistakes)} / {len(results)}")
    for name, rows in {"predictions": results, "mistakes": mistakes}.items():
        if rows:
            fig = evaluation.prediction_grid(rows, dataset)
            mlflow.log_figure(fig, f"{split}_{name}.png")
            plt.close(fig)


def log_class_metrics(split: str, results: list[evaluation.Prediction], classes: list[str]) -> None:
    """Log the metrics of each class and the confusion matrix to the active run.

    File names start with `split`.
    """
    matrix = evaluation.confusion_matrix(results, len(classes))
    metrics = evaluation.class_metrics(matrix, classes)
    mlflow.log_text(evaluation.metrics_csv(metrics), f"{split}_class_metrics.csv")
    mlflow.log_text(evaluation.confusion_csv(matrix, classes), f"{split}_confusion_matrix.csv")
    fig = evaluation.confusion_figure(matrix, classes)
    mlflow.log_figure(fig, f"{split}_confusion_matrix.png")
    plt.close(fig)


@hydra.main(version_base=None, config_path="../conf", config_name="unit_classifier")
def main(cfg: DictConfig) -> None:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)

    use_cuda = cfg.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"device: {device}")

    pretrained_cfg = timm.get_pretrained_cfg(cfg.model.name)
    assert pretrained_cfg is not None, f"no pretrained weights: {cfg.model.name}"
    preprocessing = resolve_data_config(pretrained_cfg=pretrained_cfg.to_dict())
    print(f"input preprocessing: {preprocessing}")

    transforms = build_transforms(preprocessing, cfg.dataset.augmentation)
    datasets = build_datasets(cfg.dataset, cfg.target, *transforms, include_test=cfg.evaluate_test)
    classes = datasets["train"].classes
    counts = {split: dataset.class_counts() for split, dataset in datasets.items()}
    print_class_counts(f"Samples per class ({cfg.target.label})", counts)

    loader_options: dict[str, Any] = {
        "batch_size": cfg.train.batch_size,
        "num_workers": cfg.train.num_workers,
        "persistent_workers": cfg.train.num_workers > 0,
        "pin_memory": use_cuda,
    }
    loaders = {
        split: t_data.DataLoader(dataset, shuffle=split == "train", **loader_options)
        for split, dataset in datasets.items()
    }

    model = build_head_classifier(cfg.model.name, len(classes)).to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(params=model.get_classifier().parameters(), lr=cfg.train.lr)

    mlflow.set_experiment(cfg.mlflow.experiment)
    choices = HydraConfig.get().runtime.choices
    run_name = f"{choices['target']}-{choices['dataset']}"
    with mlflow.start_run(run_name=run_name, tags=git_tags()):
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.log_dict(counts, "class_counts.json")

        results: list[evaluation.Prediction] = []
        for epoch in range(cfg.train.epochs):
            train_loss, train_acc = train_epoch(model, loaders["train"], loss_fn, optimizer, device)
            valid_loss, results = evaluate(model, loaders["valid"], loss_fn, device)
            metrics = {"train_loss": train_loss, "train_acc": train_acc}
            metrics |= split_metrics("valid", valid_loss, results, classes)
            mlflow.log_metrics(metrics, step=epoch)
            print(f"epoch {epoch}: {format_metrics(metrics)}")

        log_class_metrics("valid", results, classes)
        log_grids("valid", results, datasets["valid"])

        if cfg.evaluate_test:
            # One evaluation of the final model. Choices based on the test score bias it.
            test_loss, results = evaluate(model, loaders["test"], loss_fn, device)
            metrics = split_metrics("test", test_loss, results, classes)
            mlflow.log_metrics(metrics, step=cfg.train.epochs - 1)
            print(f"test: {format_metrics(metrics)}")
            log_class_metrics("test", results, classes)
            log_grids("test", results, datasets["test"])

        if cfg.mlflow.log_model:
            stored = model_store.StoredClassifier(model, preprocessing, classes, cfg.target.label)
            uri = model_store.store(stored, name=run_name)
            print(f"stored model: {uri}")

    # TODO: ONNX export with torch.onnx.export. Check its outputs against PyTorch's
    #       with onnxruntime.


if __name__ == "__main__":
    main()
