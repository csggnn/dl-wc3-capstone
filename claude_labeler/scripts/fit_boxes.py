"""Fit a body box below each health bar with SAM 2.1.

Usage: fit_boxes.py IMAGE_DIR BATCH_DIR

Reads `health_bars.json` and writes `sam_boxes.json`, which maps the bar id to [box, SAM score,
area relative to the prompt]. Existing entries are kept, so an interrupted run resumes. Delete the
file when the health bars change.
"""

import json
import pathlib
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from bars import Bar, is_unit_bar, prompt_box, read_json
from PIL import Image
from scipy import ndimage
from thermal import cool_down
from transformers import Sam2Model, Sam2Processor

MODEL = "facebook/sam2.1-hiera-large"
# Side of the square tiles SAM receives and free margin around a prompt, in image pixels.
TILE, MARGIN = 800, 210
# Tiles per SAM call, and images between two writes of the output.
BATCH, SAVE_EVERY = 4, 16

# Tile image, its left and top in the screenshot, and its health bars.
Tile = tuple[Image.Image, int, int, list[Bar]]


def tiles(bars: list[Bar], size: tuple[int, int]) -> Iterator[tuple[int, int, list[Bar]]]:
    """Group bars into tiles that hold each prompt with its margin."""

    def center(b: Bar) -> float:
        return (b["bar"][0] + b["bar"][2]) / 2

    left = sorted(bars, key=lambda b: (b["bar"][1], b["bar"][0]))
    limit = TILE - 2 * MARGIN
    while left:
        cx, cy = center(left[0]), left[0]["bar"][3]
        best: list[Bar] = []
        for b in left:
            if abs(center(b) - cx) > limit or b["bar"][3] - cy > limit:
                continue
            start = min(center(b), cx)
            group = [
                o
                for o in left
                if 0 <= center(o) - start <= limit and 0 <= o["bar"][3] - cy <= limit
            ]
            best = max(best, group, key=len)
        x = min(center(b) for b in best)
        yield (
            int(np.clip(x - MARGIN, 0, size[0] - TILE)),
            int(np.clip(cy - MARGIN / 2, 0, size[1] - TILE)),
            best,
        )
        ids = {b["id"] for b in best}
        left = [b for b in left if b["id"] not in ids]


def choose(
    masks: np.ndarray, scores: np.ndarray, prompt: list[float], x: int, y: int
) -> tuple[list[float], float, float]:
    """Box of the largest region of the best mask, its score and its area relative to the prompt.

    The prompt with score and area 0 if all masks are empty.
    """
    k = TILE / masks.shape[-1]
    area = (prompt[2] - prompt[0]) * (prompt[3] - prompt[1])
    best, best_rank = (prompt, 0.0, 0.0), -np.inf
    for m, s in zip(masks, scores, strict=True):
        regions = np.zeros(m.shape, np.int32)
        ndimage.label(m, output=regions)
        sizes = np.bincount(regions.ravel())[1:]
        if not len(sizes):
            continue
        ys, xs = np.nonzero(regions == 1 + np.argmax(sizes))
        box = [
            float(xs.min() * k + x),
            float(ys.min() * k + y),
            float((xs.max() + 1) * k + x),
            float((ys.max() + 1) * k + y),
        ]
        ratio = (box[2] - box[0]) * (box[3] - box[1]) / area
        rank = float(s) - (0.5 if ratio < 0.3 or ratio > 2.2 else 0)
        if rank > best_rank:
            best, best_rank = (box, float(s), ratio), rank
    return best


def load(job: tuple[pathlib.Path, list[Bar]]) -> list[Tile]:
    path, bars = job
    with Image.open(path) as source:
        im = source.convert("RGB")
    return [(im.crop((x, y, x + TILE, y + TILE)), x, y, g) for x, y, g in tiles(bars, im.size)]


class Fitter:
    """SAM on the GPU."""

    def __init__(self) -> None:
        self.processor = Sam2Processor.from_pretrained(MODEL)
        self.model = Sam2Model.from_pretrained(MODEL, dtype=torch.float16).eval()
        # The transformers wrapper of `to` hides its signature.
        self.model.to("cuda")  # pyright: ignore[reportArgumentType]

    def __call__(self, part: list[Tile]) -> dict[str, list]:
        """Fitted boxes of the health bars of some tiles, by bar id."""
        # Every tile of a call needs the same number of prompts.
        n = max(len(g) for *_, g in part)
        boxes = []
        for _, x, y, group in part:
            local = [[v - (x, y)[i % 2] for i, v in enumerate(prompt_box(b))] for b in group]
            boxes.append(local + [local[-1]] * (n - len(local)))
        points = [[[[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]] for b in q] for q in boxes]
        inputs = self.processor(
            images=[p[0] for p in part],
            input_boxes=boxes,
            input_points=points,
            input_labels=[[[1]] * n for _ in part],
            return_tensors="pt",
        ).to("cuda")
        inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.no_grad():
            out = self.model(**inputs, multimask_output=True)
        masks = (out.pred_masks > 0).cpu().numpy()
        scores = out.iou_scores.float().cpu().numpy()
        fitted = {}
        for k, (_, x, y, group) in enumerate(part):
            for j, b in enumerate(group):
                box, score, ratio = choose(masks[k, j], scores[k, j], prompt_box(b), x, y)
                box = [round(v, 1) for v in box]
                fitted[str(b["id"])] = [box, round(score, 3), round(ratio, 3)]
        return fitted


def main() -> None:
    root, batch = map(pathlib.Path, sys.argv[1:3])
    target = batch / "sam_boxes.json"
    done = read_json(target) if target.exists() else {}
    jobs = []
    for f, bars in read_json(batch / "health_bars.json").items():
        todo = [b for b in bars if is_unit_bar(b) and str(b["id"]) not in done]
        if todo:
            jobs.append((root / f, todo))
    fit = Fitter()
    torch.set_num_threads(2)
    with ThreadPoolExecutor(2) as pool:
        for start in range(0, len(jobs), SAVE_EVERY):
            images = jobs[start : start + SAVE_EVERY]
            parts = [t for ts in pool.map(load, images) for t in ts]
            for i in range(0, len(parts), BATCH):
                cool_down()
                done |= fit(parts[i : i + BATCH])
            target.write_text(json.dumps(done))
            print(start + len(images), "of", len(jobs), "images", flush=True)


if __name__ == "__main__":
    main()
