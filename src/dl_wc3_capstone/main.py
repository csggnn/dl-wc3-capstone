"""Entry point: trains the ViT Head on the Unit images and logs the run to MLflow."""

import pathlib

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
import torchvision.transforms
from omegaconf import DictConfig, OmegaConf
from timm.data.config import resolve_model_data_config


class UnitDataSet(t_data.Dataset):
    def __init__(self, root_path: pathlib.Path, transform) -> None:
        super().__init__()
        self._transform = transform
        self._path = root_path
        self._samples: list[tuple[pathlib.Path, int]] = []
        self.classes: list[str] = []
        self.class_to_idx: dict[str, int] = {}

        # Sorted, so that class ids are the same in every run and in every split.
        class_paths = sorted(p for p in root_path.iterdir() if p.is_dir())
        for class_id, class_path in enumerate(class_paths):
            class_name = class_path.name
            self.class_to_idx[class_name] = class_id
            self.classes.append(class_name)
            for sample_path in sorted(class_path.iterdir()):
                self._samples.append((sample_path, class_id))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        """Transformed image, class id and image file path of sample `index`."""
        im, class_id = self._samples[index]
        image = PIL.Image.open(im).convert("RGB")
        return (self._transform(image), class_id, str(im))


def eval_imgrid(results: list[tuple[str, int, int]], classes: list[str], cols: int = 6):
    """Grid of (image path, true class id, predicted class id) results.

    Each cell shows the image file, its name, and the true and predicted class.
    The title is green when the prediction is correct and red when it is wrong.
    """
    rows = max(1, (len(results) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    # The grid can have more cells than results. zip stops at the last result.
    for ax, (path, true_id, pred_id) in zip(axes.flat, results, strict=False):
        ax.imshow(PIL.Image.open(path).convert("RGB"))
        ax.set_title(
            f"{pathlib.Path(path).name}\ntrue: {classes[true_id]}\npred: {classes[pred_id]}",
            color="green" if true_id == pred_id else "red",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


def flatten(tree: object, prefix: str = "") -> dict[str, object]:
    """Nested dicts as one dict with dotted keys: {"a": {"b": 1}} -> {"a.b": 1}."""
    if not isinstance(tree, dict):
        return {prefix: tree}
    flat: dict[str, object] = {}
    for key, value in tree.items():
        flat |= flatten(value, f"{prefix}.{key}" if prefix else str(key))
    return flat


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)

    use_cuda = cfg.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    # 1. Model: pretrained ViT-S/16 Backbone with a new, randomly initialised Head of
    #    `num_classes` outputs. `print(model)` shows the layers; the Head is `model.head`.
    model = timm.create_model(cfg.model.name, pretrained=True, num_classes=cfg.model.num_classes)
    assert isinstance(model, timm.models.VisionTransformer)
    model = model.to(device)

    # Only the Head parameters are trainable. This setting is made once. Switching the
    # model between eval() and train() does not change it.
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True

    # Input size, mean and std used in the Backbone's pretraining.
    # Images must be resized and normalised with these values.
    data_config = resolve_model_data_config(model)
    test_transf = timm.data.transforms_factory.create_transform(**data_config, is_training=False)
    train_transf = timm.data.transforms_factory.create_transform(**data_config, is_training=True)

    assert isinstance(test_transf, torchvision.transforms.Compose)
    assert isinstance(train_transf, torchvision.transforms.Compose)

    print(f"device: {device}")
    print(f"input preprocessing: {data_config}")

    data_root = pathlib.Path(cfg.data.root)
    train_dataset = UnitDataSet(data_root / "train", transform=train_transf)
    batch_size = cfg.train.batch_size
    train_dataloader = t_data.DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

    test_dataset = UnitDataSet(data_root / "test", transform=test_transf)
    test_dataloader = t_data.DataLoader(test_dataset, shuffle=False, batch_size=batch_size)

    # Class ids come from the sorted folder names of each split. Both splits must have the
    # same folders, or the same id would mean a different class in each.
    assert train_dataset.classes == test_dataset.classes
    assert len(train_dataset.classes) == cfg.model.num_classes, (
        f"{len(train_dataset.classes)} class folders, model.num_classes={cfg.model.num_classes}"
    )

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(params=model.get_classifier().parameters(), lr=cfg.train.lr)

    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run():
        # Every config value as a run parameter, with dotted names, e.g. `train.lr`.
        mlflow.log_params(flatten(OmegaConf.to_container(cfg, resolve=True)))

        # (image path, true id, predicted id) per test image, from the latest evaluation.
        results: list[tuple[str, int, int]] = []

        for epoch in range(cfg.train.epochs):
            # train() and eval() switch layers that behave differently in training,
            # such as dropout.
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

            # Evaluation.
            model.eval()
            loss_sum = 0.0
            results = []
            with torch.no_grad():
                for images, lab_ids, paths in test_dataloader:
                    images = images.to(device)
                    lab_ids = lab_ids.to(device)
                    logits = model(images)
                    loss = loss_fn(logits, lab_ids)
                    loss_sum += loss.item() * len(lab_ids)
                    preds = logits.argmax(dim=1)
                    results += zip(paths, lab_ids.tolist(), preds.tolist(), strict=True)
            test_loss = loss_sum / len(results)
            test_acc = sum(true_id == pred_id for _, true_id, pred_id in results) / len(results)
            mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc}, step=epoch)
            print(f"epoch {epoch}: test loss {test_loss:.3f}, test acc {test_acc:.2%}")

        # Prediction grids of the last epoch, in the run's Artifacts tab.
        fig = eval_imgrid(results, test_dataset.classes)
        mlflow.log_figure(fig, "test_predictions.png")
        plt.close(fig)

        mistakes = [r for r in results if r[1] != r[2]]
        if mistakes:
            fig = eval_imgrid(mistakes, test_dataset.classes)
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
            example = torch.zeros(2, *data_config["input_size"]).numpy()
            # MLflow's check of the example loads the model on the GPU when there is one,
            # which a model saved from the CPU does not support. The check is skipped.
            mlflow_pytorch.log_model(
                model, name="model", input_example=example, validate_serving_input=False
            )

    # 6. Evaluation: accuracy and confusion matrix on a labeled test set.

    # 7. ONNX: export with torch.onnx.export, then check its outputs against PyTorch's
    #    with onnxruntime.


if __name__ == "__main__":
    main()
