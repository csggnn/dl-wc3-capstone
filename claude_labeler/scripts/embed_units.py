"""Crop and embed the unit below each health bar with DINOv2.

Usage: embed_units.py IMAGE_DIR BATCH_DIR

Reads `health_bars.json` and writes `units.npz` with `ids`, `im` (224 px crops) and `f` (class token
and mean of the central patches, both normalized).
"""

import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from bars import Bar, is_unit_bar, read_json
from PIL import Image
from thermal import cool_down
from transformers import AutoModel

MODEL = "facebook/dinov2-base"
SIDE = 224
WORKERS = 5


def crops(job: tuple[pathlib.Path, list[Bar]]) -> list[tuple[int, np.ndarray]]:
    path, bars = job
    with Image.open(path) as source:
        im = source.convert("RGB")
    out = []
    for b in bars:
        left, top, right, _ = b["bar"]
        w, cx = min(max((right - left) * 1.45, 115), 250), (left + right) / 2
        if b["kind"] == "hero":
            w, cx = max(w, 165), cx - 8
        y = top - 10
        c = im.crop((int(cx - w / 2), int(y), int(cx + w / 2), int(y + w)))
        a = np.asarray(c.resize((SIDE, SIDE), Image.Resampling.BICUBIC), np.float32)
        mean = a.mean()
        if mean < 60:
            a = np.clip(a * min(2.2, 70 / max(mean, 1)), 0, 255)
        out.append((b["id"], a.astype(np.uint8)))
    return out


def embed(images: np.ndarray) -> np.ndarray:
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    normalize = torch.nn.functional.normalize
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 64):
            cool_down()
            x = torch.from_numpy(images[i : i + 64]).cuda().permute(0, 3, 1, 2).float() / 255
            h = model(((x - mean) / std).half()).last_hidden_state.float()
            center = h[:, 1:].reshape(len(h), 16, 16, -1)[:, 1:13, 3:13].mean((1, 2))
            both = [normalize(h[:, 0], dim=1), normalize(center, dim=1)]
            out.append(torch.cat(both, 1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    root, batch = map(pathlib.Path, sys.argv[1:3])
    bars = read_json(batch / "health_bars.json")
    jobs = [(root / f, [b for b in found if is_unit_bar(b)]) for f, found in bars.items()]
    with ProcessPoolExecutor(WORKERS) as pool:
        cells = [c for cs in pool.map(crops, jobs, chunksize=4) for c in cs]
    images = np.stack([c for _, c in cells])
    np.savez(batch / "units.npz", ids=np.array([i for i, _ in cells]), f=embed(images), im=images)
    print(len(cells), "units")


if __name__ == "__main__":
    main()
