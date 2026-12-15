import pathlib

import matplotlib.pyplot as plt
import PIL.Image
import timm
import timm.data.config
import timm.data.imagenet_info
import timm.data.transforms_factory
import torch
import torchvision.transforms

SAMPLES_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "samples"

test_im_names = sorted(SAMPLES_DIR.glob("*.png"))
assert test_im_names, f"no .png images in {SAMPLES_DIR}"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = timm.create_model("vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=True)
model.to(device).eval()


data_config = timm.data.config.resolve_model_data_config(model)
transf = timm.data.transforms_factory.create_transform(**data_config, is_training=False)
assert isinstance(transf, torchvision.transforms.Compose)
subset = timm.data.imagenet_info.infer_imagenet_subset(model)
assert subset is not None, "model has no ImageNet head"
imagenet_info = timm.data.imagenet_info.ImageNetInfo(subset)

# squeeze=False keeps `axes` a 2D array, also for a single image.
fig, axes = plt.subplots(1, len(test_im_names), squeeze=False)

# Run each sample image through the model and show the top 3 ImageNet classes.
for ax, im_name in zip(axes[0], test_im_names, strict=True):
    im = PIL.Image.open(im_name).convert("RGB")
    ax.imshow(im)
    x = transf(im)
    assert isinstance(x, torch.Tensor)
    x = x.unsqueeze(0).to(device)
    with torch.no_grad():
        y = model(x)
    top = y.softmax(dim=-1).topk(3)
    win_text = "classification:"
    # [0] selects the single image of the batch.
    for w_id, w_p in zip(top.indices[0].tolist(), top.values[0].tolist(), strict=True):
        win_text += f"\n{imagenet_info.index_to_description(w_id).split(',')[0]}: {w_p:.2f}"
    ax.set_title(im_name.stem)
    ax.set_xlabel(win_text)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
plt.show()
