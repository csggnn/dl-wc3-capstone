"""Trains the Head to classify Unit crops by Unit type or player color, and logs to MLflow."""

import pathlib
from collections.abc import Callable
from typing import Any, NamedTuple

import hydra
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch as mlflow_pytorch
import PIL.Image
import timm
import timm.data
import torch
import torch.optim
import torch.utils.data as t_data
from matplotlib.figure import Figure
from omegaconf import DictConfig, OmegaConf
from timm.data.config import resolve_data_config
from torchvision.transforms import Compose

from dl_wc3_capstone.data import UnitDataSet

# Turns a Unit crop into an input tensor of the model.
Transform = Callable[[PIL.Image.Image], torch.Tensor]


class Prediction(NamedTuple):
    """True and predicted class id of sample `sample_index` of a `UnitDataSet`."""

    sample_index: int
    true_id: int
    pred_id: int


def prediction_grid(
    results: list[Prediction], dataset: UnitDataSet, cols: int = 6, max_cells: int = 60
) -> Figure:
    """Plot crops of `dataset` with their true and predicted classes.

    One cell per result. More than `max_cells` results are reduced to `max_cells` results at
    even distances in the list. Each cell shows the crop, the sample name, and the true and
    predicted class. The cell title is green for a correct prediction and red for a wrong one.

    Returns:
        The figure. The caller closes it.
    """
    if len(results) > max_cells:
        results = [results[i * len(results) // max_cells] for i in range(max_cells)]
    classes = dataset.classes
    rows = max(1, (len(results) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (index, true_id, pred_id) in zip(axes.flat[: len(results)], results, strict=True):
        ax.imshow(dataset.crop(index))
        ax.set_title(
            f"{dataset.name(index)}\ntrue: {classes[true_id]}\npred: {classes[pred_id]}",
            color="green" if true_id == pred_id else "red",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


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
        The training transform and the test transform.
    """
    create_transform = timm.data.transforms_factory.create_transform
    train_transform = create_transform(
        **preprocessing,
        is_training=True,
        scale=tuple(augmentation.scale),
        ratio=tuple(augmentation.ratio),
        hflip=augmentation.hflip,
        color_jitter=tuple(augmentation.color_jitter),
    )
    test_transform = create_transform(**preprocessing, is_training=False)
    # The return type of `create_transform` depends on its arguments.
    assert isinstance(train_transform, Compose)
    assert isinstance(test_transform, Compose)
    return train_transform, test_transform


def build_datasets(
    dataset: DictConfig,
    target: DictConfig,
    train_transform: Transform,
    test_transform: Transform,
) -> tuple[UnitDataSet, UnitDataSet]:
    """Build the training and test datasets.

    Args:
        dataset: Images, annotations and split, `dataset` in the config.
        target: Label to predict and its classes, `target` in the config.
        train_transform: Transform of the training crops.
        test_transform: Transform of the test crops.
    """
    train_folders = list(dataset.train_folders)
    test_folders = list(dataset.test_folders)
    if shared := sorted(set(train_folders) & set(test_folders)):
        raise ValueError(f"folders in both splits: {shared}")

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

    return build(train_folders, train_transform), build(test_folders, test_transform)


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


def print_class_counts(counts: dict[str, dict[str, int]]) -> None:
    """Print the samples of each class in each split. Classes without samples are marked."""
    print(f"{'class':<24}" + "".join(f"{split:>8}" for split in counts))
    for name in next(iter(counts.values())):
        row = [split_counts[name] for split_counts in counts.values()]
        mark = "" if all(row) else "  <- empty"
        print(f"{name:<24}" + "".join(f"{n:>8}" for n in row) + mark)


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
) -> tuple[float, list[Prediction]]:
    """Returns the mean loss and one prediction per sample, in the order of `loader`."""
    model.eval()
    loss_sum = 0.0
    results: list[Prediction] = []
    with torch.no_grad():
        for images, lab_ids, indices in loader:
            images = images.to(device)
            lab_ids = lab_ids.to(device)
            logits = model(images)
            loss_sum += loss_fn(logits, lab_ids).item() * len(lab_ids)
            preds = logits.argmax(dim=1)
            rows = zip(indices.tolist(), lab_ids.tolist(), preds.tolist(), strict=True)
            results += [Prediction(*row) for row in rows]
    return loss_sum / len(results), results


def log_grids(results: list[Prediction], dataset: UnitDataSet) -> None:
    """Log prediction grids to the Artifacts tab of the active run."""
    mistakes = [r for r in results if r.true_id != r.pred_id]
    print(f"test mistakes: {len(mistakes)} / {len(results)}")
    for name, rows in {"test_predictions": results, "test_mistakes": mistakes}.items():
        if rows:
            fig = prediction_grid(rows, dataset)
            mlflow.log_figure(fig, f"{name}.png")
            plt.close(fig)


def log_model(model: torch.nn.Module, input_size: tuple[int, ...]) -> None:
    """Log the model to the active run. Moves it to the CPU."""
    # Stored on the CPU, so it loads on machines without a GPU. The saved format
    # (pt2) records the model's computation by running it on `input_example`.
    # Only the example's shape and dtype matter, so it holds zeros. The batch
    # size of the saved model is variable only when the example has more than
    # one image.
    model = model.cpu().eval()
    example = torch.zeros(2, *input_size).numpy()
    # MLflow's check of the example loads the model on the GPU when there is one,
    # which a model saved from the CPU does not support. The check is skipped.
    mlflow_pytorch.log_model(
        model, name="model", input_example=example, validate_serving_input=False
    )


@hydra.main(version_base=None, config_path="conf", config_name="unit_classifier")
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
    train_dataset, test_dataset = build_datasets(cfg.dataset, cfg.target, *transforms)
    counts = {"train": train_dataset.class_counts(), "test": test_dataset.class_counts()}
    print_class_counts(counts)

    loader_options: dict[str, Any] = {
        "batch_size": cfg.train.batch_size,
        "num_workers": cfg.train.num_workers,
        "persistent_workers": cfg.train.num_workers > 0,
        "pin_memory": use_cuda,
    }
    train_loader = t_data.DataLoader(train_dataset, shuffle=True, **loader_options)
    test_loader = t_data.DataLoader(test_dataset, shuffle=False, **loader_options)

    num_classes = len(train_dataset.classes)
    model = build_head_classifier(cfg.model.name, num_classes).to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(params=model.get_classifier().parameters(), lr=cfg.train.lr)

    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run():
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.log_dict(counts, "class_counts.json")

        results: list[Prediction] = []
        for epoch in range(cfg.train.epochs):
            train_loss, train_acc = train_epoch(model, train_loader, loss_fn, optimizer, device)
            mlflow.log_metrics({"train_loss": train_loss, "train_acc": train_acc}, step=epoch)
            print(f"epoch {epoch}: train loss {train_loss:.3f}, train acc {train_acc:.2%}")

            test_loss, results = evaluate(model, test_loader, loss_fn, device)
            test_acc = sum(r.true_id == r.pred_id for r in results) / len(results)
            mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc}, step=epoch)
            print(f"epoch {epoch}: test loss {test_loss:.3f}, test acc {test_acc:.2%}")

        log_grids(results, test_dataset)
        if cfg.mlflow.log_model:
            log_model(model, preprocessing["input_size"])

    # TODO: confusion matrix of the last evaluation.
    # TODO: ONNX export with torch.onnx.export. Check its outputs against PyTorch's
    #       with onnxruntime.


if __name__ == "__main__":
    main()
