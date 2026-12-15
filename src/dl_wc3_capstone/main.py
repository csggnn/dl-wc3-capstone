"""Entry point: builds the model and runs one forward pass on a random batch."""

import hydra
import timm
import torch
from omegaconf import DictConfig
from timm.data.config import resolve_model_data_config


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    use_cuda = cfg.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    # 1. Model: pretrained ViT-S/16 Backbone with a new, randomly initialised Head of
    #    `num_classes` outputs. `print(model)` shows the layers; the Head is `model.head`.
    model = timm.create_model(cfg.model.name, pretrained=True, num_classes=cfg.model.num_classes)
    model = model.to(device)

    # Input size, mean and std used in the Backbone's pretraining.
    # Images must be resized and normalised with these values.
    data_config = resolve_model_data_config(model)
    print(f"device: {device}")
    print(f"input preprocessing: {data_config}")

    # Smoke check: random images in, one score per Unit type out.
    model.eval()
    batch = torch.randn(cfg.train.batch_size, *data_config["input_size"], device=device)
    with torch.no_grad():
        logits = model(batch)
    print(f"logits shape: {tuple(logits.shape)}")

    # 2. Data: datasets and data loaders for data/train, data/val and data/test.
    #    torchvision.datasets.ImageFolder reads the folder layout; timm.data.create_transform
    #    builds the transforms from `data_config`.

    # 3. Trainable parameters: choose which Backbone layers stay frozen
    #    (`requires_grad = False`) and which train together with the Head.

    # 4. Training loop: loss, optimizer, epochs over train, validation after each epoch.

    # 5. MLflow: log the config as parameters, losses and accuracy as metrics, the model.

    # 6. Evaluation: accuracy and confusion matrix on data/test.

    # 7. ONNX: export with torch.onnx.export, then check its outputs against PyTorch's
    #    with onnxruntime.


if __name__ == "__main__":
    main()
