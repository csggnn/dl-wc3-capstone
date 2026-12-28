"""Trains the Head to classify Unit crops by Unit type and logs the run to MLflow."""

import pathlib
from typing import NamedTuple

import hydra
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch as mlflow_pytorch
import timm
import timm.data
import torch
import torch.optim
import torch.utils.data as t_data
import torchvision.transforms
from matplotlib.figure import Figure
from omegaconf import DictConfig, OmegaConf
from timm.data.config import resolve_model_data_config

from dl_wc3_capstone.data import UnitDataSet


class Prediction(NamedTuple):
    """True and predicted Unit type id of sample `sample_index` of a `UnitDataSet`."""

    sample_index: int
    true_id: int
    pred_id: int


def prediction_grid(results: list[Prediction], dataset: UnitDataSet, cols: int = 6) -> Figure:
    """Plot crops of `dataset` with their true and predicted Unit types.

    One cell per result. Each cell shows the crop, the sample name, and the true and
    predicted Unit type. The cell title is green for a correct prediction and red for a
    wrong one.

    Returns:
        The figure. The caller closes it.
    """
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


@hydra.main(version_base=None, config_path="conf", config_name="t1_unit_classifier")
def main(cfg: DictConfig) -> None:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)

    use_cuda = cfg.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    # `num_classes` replaces the pretrained Head with a randomly initialised one.
    model = timm.create_model(cfg.model.name, pretrained=True, num_classes=cfg.model.num_classes)
    assert isinstance(model, timm.models.VisionTransformer)
    model = model.to(device)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True
    # eval() and train() do not change requires_grad.

    pretrain_preprocessing = resolve_model_data_config(model)
    create_transform = timm.data.transforms_factory.create_transform
    test_transf = create_transform(**pretrain_preprocessing, is_training=False)
    train_transf = create_transform(**pretrain_preprocessing, is_training=True)

    assert isinstance(test_transf, torchvision.transforms.Compose)
    assert isinstance(train_transf, torchvision.transforms.Compose)

    print(f"device: {device}")
    print(f"input preprocessing: {pretrain_preprocessing}")

    data_root = pathlib.Path(cfg.data.root)
    annotations = pathlib.Path(cfg.data.annotations)
    min_box_pixels = cfg.data.min_box_pixels
    train_dataset = UnitDataSet(
        annotations, data_root, ["train"], train_transf, min_box_pixels=min_box_pixels
    )
    batch_size = cfg.train.batch_size
    train_dataloader = t_data.DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

    test_dataset = UnitDataSet(
        annotations, data_root, ["test"], test_transf, min_box_pixels=min_box_pixels
    )
    test_dataloader = t_data.DataLoader(test_dataset, shuffle=False, batch_size=batch_size)

    assert len(train_dataset.classes) == cfg.model.num_classes, (
        f"{len(train_dataset.classes)} COCO categories, model.num_classes={cfg.model.num_classes}"
    )

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(params=model.get_classifier().parameters(), lr=cfg.train.lr)

    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run():
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))

        results: list[Prediction] = []

        for epoch in range(cfg.train.epochs):
            model.train()
            loss_sum = 0.0
            correct = 0
            seen = 0
            for images, lab_ids, _ in train_dataloader:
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

            train_loss = loss_sum / seen
            train_acc = correct / seen
            mlflow.log_metrics({"train_loss": train_loss, "train_acc": train_acc}, step=epoch)
            print(f"epoch {epoch}: train loss {train_loss:.3f}, train acc {train_acc:.2%}")

            model.eval()
            loss_sum = 0.0
            results = []
            with torch.no_grad():
                for images, lab_ids, indices in test_dataloader:
                    images = images.to(device)
                    lab_ids = lab_ids.to(device)
                    logits = model(images)
                    loss = loss_fn(logits, lab_ids)
                    loss_sum += loss.item() * len(lab_ids)
                    preds = logits.argmax(dim=1)
                    rows = zip(indices.tolist(), lab_ids.tolist(), preds.tolist(), strict=True)
                    results += [Prediction(*row) for row in rows]
            test_loss = loss_sum / len(results)
            test_acc = sum(r.true_id == r.pred_id for r in results) / len(results)
            mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc}, step=epoch)
            print(f"epoch {epoch}: test loss {test_loss:.3f}, test acc {test_acc:.2%}")

        # Prediction grids of the last epoch, in the run's Artifacts tab.
        fig = prediction_grid(results, test_dataset)
        mlflow.log_figure(fig, "test_predictions.png")
        plt.close(fig)

        mistakes = [r for r in results if r.true_id != r.pred_id]
        if mistakes:
            fig = prediction_grid(mistakes, test_dataset)
            mlflow.log_figure(fig, "test_mistakes.png")
            plt.close(fig)
        print(f"test mistakes: {len(mistakes)} / {len(results)}")

        if cfg.mlflow.log_model:
            # Stored on the CPU, so it loads on machines without a GPU. The saved format
            # (pt2) records the model's computation by running it on `input_example`.
            # Only the example's shape and dtype matter, so it holds zeros. The batch
            # size of the saved model is variable only when the example has more than
            # one image.
            model = model.cpu().eval()
            example = torch.zeros(2, *pretrain_preprocessing["input_size"]).numpy()
            # MLflow's check of the example loads the model on the GPU when there is one,
            # which a model saved from the CPU does not support. The check is skipped.
            mlflow_pytorch.log_model(
                model, name="model", input_example=example, validate_serving_input=False
            )

    # TODO: confusion matrix of the last evaluation.
    # TODO: ONNX export with torch.onnx.export. Check its outputs against PyTorch's
    #       with onnxruntime.


if __name__ == "__main__":
    main()
