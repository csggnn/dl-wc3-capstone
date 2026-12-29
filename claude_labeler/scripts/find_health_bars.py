"""Find Warcraft III health bars in 2560x960 screenshots of videos.

Usage: find_health_bars.py IMAGE_DIR BATCH_DIR [--skip COCO_JSON] [--previews]

IMAGE_DIR is searched recursively. `--skip` leaves out the images that COCO_JSON lists.
BATCH_DIR receives `health_bars.json`, and `bars/` with the marked images for `--previews`.
"""

import argparse
import json
import pathlib
from collections.abc import Iterator
from functools import partial
from itertools import pairwise
from multiprocessing import Pool

import numpy as np
from bars import Bar, read_json
from PIL import Image, ImageDraw
from scipy import ndimage
from thermal import cool_down

IMAGE_SIZE = (2560, 960)
# The image is resized to this size. Pixel constants refer to it, except where noted.
VIEW = (2880, 1080)
# Slots of the hero bars in the W3Booster overlay (x0, y0, x1, y1), present in some videos.
OVERLAY_BARS = tuple(
    (x0, y0, x1, y0 + 32) for x0, x1 in ((0, 102), (2725, 2880)) for y0 in (115, 254, 394)
)
# Rows and columns of the hero bars in the overlay, in image pixels.
OVERLAY_ROWS = ((93, 103), (216, 226), (339, 351))
OVERLAY_COLUMNS = ((0, 106), (2436, 2560))
# Distance between the black frame rows above and below the fill.
SPACING = (13, 14, 15)
MIN_WIDTH = 42
BUILDING_WIDTH = 190
WORKERS = 6
SUFFIXES = (".png", ".jpg", ".jpeg")
PREVIEW_COLORS = {"unit": "red", "hero": "magenta", "building": "cyan"}

Box = list[int]


def runs(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    """Start and end of the True runs of a 1-D mask."""
    e = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    for s, t in zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0], strict=True):
        yield int(s), int(t)


def fill_hits(a: np.ndarray, v: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (gap, hits, mean fill color) for each frame spacing.

    A hit (y, x) has the upper frame in row y, the lower frame in row y + gap and a fill between.
    """
    n = a.shape[0] - max(SPACING) - 1
    first = a[5 : 5 + n]
    low, high, total = first.copy(), first.copy(), first.astype(np.float32)
    for k in range(6, 11):
        row = a[k : k + n]
        np.minimum(low, row, out=low)
        np.maximum(high, row, out=high)
        total += row
    mean = total / 6
    top = mean.max(2)
    spread = (high - low).max(2)
    color = (top >= 40) & (mean[..., 2] <= 0.52 * top) & (mean[..., 2] + 12 < top)
    # The first fill rows are a highlight.
    color &= np.maximum(v[3 : 3 + n], v[4 : 4 + n]) >= 1.08 * top
    flat = spread <= 0.3 * top + 8
    step = np.zeros_like(top)
    step[:, 2:-2] = np.abs(mean[:, 4:] - mean[:, :-4]).max(2)
    fill = color & flat & (step <= 0.2 * top + 5)
    # Scaling can place a frame line between two rows. That side is then dark gray.
    dark, gray = np.maximum(14, 0.22 * top), np.maximum(16, 0.42 * top)
    for gap in SPACING:
        up, down = v[:n], v[gap : gap + n]
        frame = (np.minimum(up, down) <= dark) & (np.maximum(up, down) <= gray)
        yield gap, fill & frame, mean


def fills(a: np.ndarray, v: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Fills as (width, row, frame spacing, start, end), widest first."""
    found = []
    for gap, hit, mean in fill_hits(a, v):
        for y in np.nonzero(hit.sum(1) >= 2)[0].tolist():
            for s, e in runs(ndimage.binary_closing(hit[y], np.ones(15))):
                if e - s < 2:
                    continue
                # A hue step separates two bars that touch.
                col = mean[y, s:e]
                hue = (col[:, 0] - col[:, 1]) / col.max(1)
                cuts = np.nonzero(np.abs(hue[4:] - hue[:-4]) > 0.35)[0]
                parts = [s, s + int(cuts[len(cuts) // 2]) + 2, e] if len(cuts) else [s, e]
                found += [(q - p, y, gap, p, q) for p, q in pairwise(parts) if q - p >= 2]
    return sorted(found, reverse=True)


def filled_bar(v: np.ndarray, y: int, gap: int, start: int, end: int) -> Box:
    """Rectangle of a bar from its fill. The empty part is black over the full fill height."""
    empty = np.sort(v[y + 1 : y + gap], axis=0)[-2] <= 20
    # The transition from fill to black is blurred over a few columns.
    right = end
    while right < v.shape[1] and empty[right : right + (10 if right < end + 10 else 4)].any():
        right += 1
    left = start
    while left > 0 and start - left < 4 and v[y + 3 : y + 11, left - 1].mean() < 30:
        left -= 1
    return [left, y - 1, right, y + gap + 2]


def empty_bars(v: np.ndarray) -> list[Box]:
    """Black rectangles with the size of a unit bar and a brighter surrounding."""
    h = 15
    black = (v <= 14).astype(np.float32)
    # Fraction of black rows in each column window of the bar height.
    full = ndimage.uniform_filter1d(black, h, axis=0, origin=-(h // 2)) > 0.92
    out: list[Box] = []
    rows = np.nonzero(full.sum(1) >= 70)[0]
    for y in rows[(rows >= 3) & (rows < v.shape[0] - h - 4)].tolist():
        for s, e in runs(full[y]):
            if not 70 <= e - s <= 175:
                continue
            around = (v[y - 3, s:e], v[y + h + 2, s:e])
            if min(np.mean(x > 22) for x in around) < 0.85:
                continue
            if not any(abs(o[1] - y) < 12 and o[0] < e and s < o[2] for o in out):
                out.append([s, y, e, y + h])
    return out


def overlap(p: Box, q: Box) -> bool:
    return p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3]


def classify(a: np.ndarray, box: Box) -> Bar:
    left, top, right, bottom = box

    def gold(z: np.ndarray) -> bool:
        """True if one row of z is an even gold line."""
        c = np.median(z, axis=1)
        even = np.abs(z.max(2) - c.max(1)[:, None]) <= 0.2 * c.max(1)[:, None]
        hue = (c[:, 0] > 60) & (c[:, 0] > c[:, 1]) & (c[:, 1] > 1.15 * c[:, 2])
        return bool((hue & (even.mean(1) > 0.7)).any())

    above = a[max(top - 6, 0) : top, left:right]
    below = a[bottom : bottom + 6, left:right]
    hero = len(above) > 0 and len(below) > 0 and gold(above) and gold(below)
    z = a[bottom : bottom + 14, left:right]
    blue = (z[..., 2] > 60) & (z[..., 2] > 1.25 * z[..., 1]) & (z[..., 1] > 1.2 * z[..., 0])
    mana = bool(z.size and (blue.sum(0) >= 4).mean() > 0.05 and (z.max(2) <= 16).any(1).any())
    kind = "hero" if hero else "building" if right - left >= BUILDING_WIDTH else "unit"
    return {"bar": box, "kind": kind, "mana": mana or hero}


def find(a: np.ndarray) -> list[Bar]:
    """Health bars of a view, an int16 array (rows, cols, 3)."""
    v = a.max(2)
    boxes: list[tuple[int, Box]] = []
    for _, y, gap, s, e in fills(a, v):
        if not any(abs(o - y) < 12 and b[0] - 3 < e and s < b[2] + 3 for o, b in boxes):
            boxes.append((y, filled_bar(v, y, gap, s, e)))
    filled = [b for _, b in boxes]
    empty = [b for b in empty_bars(v) if not any(overlap(b, o) for o in filled)]
    return [classify(a, b) for b in filled + empty if b[2] - b[0] >= MIN_WIDTH]


def hero_frames(im: Image.Image) -> list[Bar]:
    """Health bars of heroes, located by the gold level box at their left, in image pixels.

    Compression blends the gold frame into the black rows that fill_hits() needs.
    """
    a = np.asarray(im).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    line = (r > 150) & (g > 135) & (b < 0.86 * r) & (abs(r - g) < 45)
    side = (r > 105) & (g > 0.68 * r) & (g < 1.02 * r) & (b < 0.75 * r)
    box = (a.max(2) < 72) & (a.max(2) > 24)
    height, width = r.shape

    # Corners below which a gold line starts.
    c = np.pad(line.cumsum(1, dtype=np.int32), ((0, 0), (1, 0)))
    n = c[:, 46 : 46 + width - 70] - c[:, 4 : 4 + width - 70]
    ys, xs = np.nonzero(np.maximum(n[: height - 32], n[1 : height - 31]) >= 15)
    top = np.maximum(n[ys, xs], n[ys + 1, xs]) / 42

    def share(mask: np.ndarray, dy: int, dx: int, h: int, w: int) -> np.ndarray:
        """Share of True pixels in the window at offset (dy, dx) from each corner."""
        y, x = ys + dy, xs + dx
        c = np.pad(mask.cumsum(0, dtype=np.int32).cumsum(1), ((1, 0), (1, 0)))
        return (c[y + h, x + w] - c[y, x + w] - c[y + h, x] + c[y, x]) / (h * w)

    parts = [
        top,
        share(side, 6, 1, 18, 2),
        share(side, 6, 45, 18, 2),
        share(box, 6, 6, 18, 8),
        share(box, 6, 36, 18, 6),
    ]
    score = np.minimum(np.mean(parts, 0), np.min(parts, 0) + 0.45)
    out: list[Bar] = []
    while len(score):
        i = int(np.argmax(score))
        y, x = int(ys[i]), int(xs[i])
        if score[i] < 0.8:
            break
        score[(abs(ys - y) <= 12) & (abs(xs - x) <= 30)] = 0
        gold = line[y : y + 2, x + 46 : x + 300].any(0)
        gold = ndimage.binary_closing(np.pad(gold, 8), np.ones(7))[8:-8]
        length = int(np.argmin(np.append(gold, False)))
        # The usual widths are 92, 112 and 146. A covered frame gives a short run.
        end = x + 46 + length - 4 if length >= 85 else min(x + 52 + 92, width)
        out.append({"bar": [x + 52, y + 2, end, y + 17], "kind": "hero", "mana": True})
    return out


def same_bar(p: Box, q: Box) -> bool:
    w = min(p[2], q[2]) - max(p[0], q[0])
    return abs(p[1] - q[1]) <= 6 and w > 0.6 * min(p[2] - p[0], q[2] - q[0])


def in_overlay(view: Box, image: Box) -> bool:
    """True for a bar of the overlay, given in view and in image pixels."""
    if any(
        x0 <= view[0] and view[2] <= x1 and y0 <= view[1] and view[3] <= y1
        for x0, y0, x1, y1 in OVERLAY_BARS
    ):
        return True
    return any(y0 <= image[1] <= y1 for y0, y1 in OVERLAY_ROWS) and any(
        x0 <= image[0] and image[2] <= x1 for x0, x1 in OVERLAY_COLUMNS
    )


def bars_of(im: Image.Image) -> list[Bar]:
    """Health bars of an image from top to bottom, in image pixels."""
    if im.size != IMAGE_SIZE:
        raise ValueError(f"image size {im.size}, expected {IMAGE_SIZE}")
    view = np.asarray(im.resize(VIEW, Image.Resampling.BICUBIC)).astype(np.int16)
    scale = IMAGE_SIZE[0] / VIEW[0]
    heroes = hero_frames(im)
    out = []
    for b in find(view):
        box = [round(c * scale) for c in b["bar"]]
        if in_overlay(b["bar"], box) or any(same_bar(box, h["bar"]) for h in heroes):
            continue
        out.append(b | {"bar": box})
    return sorted(out + heroes, key=lambda b: (b["bar"][1], b["bar"][0]))


def work(root: pathlib.Path, previews: pathlib.Path | None, path: pathlib.Path) -> list[Bar]:
    cool_down()
    with Image.open(path) as source:
        im = source.convert("RGB")
    try:
        found = bars_of(im)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    if previews:
        d = ImageDraw.Draw(im)
        for b in found:
            left, top, right, bottom = b["bar"]
            c = PREVIEW_COLORS[b["kind"]]
            d.rectangle((left - 5, top - 5, right + 4, bottom + 4), outline=c, width=3)
        target = previews / path.relative_to(root).with_suffix(".jpg")
        target.parent.mkdir(parents=True, exist_ok=True)
        im.save(target, quality=85)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=pathlib.Path)
    parser.add_argument("batch", type=pathlib.Path)
    parser.add_argument("--skip", type=pathlib.Path)
    parser.add_argument("--previews", action="store_true")
    args = parser.parse_args()
    known = {i["file_name"] for i in read_json(args.skip)["images"]} if args.skip else set()
    paths = [
        f
        for f in sorted(args.images.rglob("*"))
        if f.suffix.lower() in SUFFIXES and f.name not in known
    ]
    job = partial(work, args.images, args.batch / "bars" if args.previews else None)
    result: dict[str, list[Bar]] = {}
    count = 0
    with Pool(WORKERS) as pool:
        for path, found in zip(paths, pool.imap(job, paths), strict=True):
            result[str(path.relative_to(args.images))] = [
                {"id": i, **b} for i, b in enumerate(found, count)
            ]
            count += len(found)
    args.batch.mkdir(parents=True, exist_ok=True)
    (args.batch / "health_bars.json").write_text(json.dumps(result))
    print(len(result), "images", count, "health bars")


if __name__ == "__main__":
    main()
