"""Suggest a unit type for each health bar and draw review sheets for each match.

Usage: suggest_types.py BATCH_DIR REF_DIR LABELS_DIR MATCH=CODE,... ...

REF_DIR holds `health_bars.json` and `units.npz` of the labeled images. LABELS_DIR holds their label
files. MATCH=CODE lists the codes of the unit types that can appear in a match, e.g.
E14_M1=HU,OR,NU.

A type is a candidate if its median bar width in the labeled images differs from the bar by
WIDTH_GAP px or less. A ridge classifier on the embeddings ranks the candidates. Bars that match no
width are ranked over all types of the match and marked with `?`.

BATCH_DIR receives `suggested_types.txt`, in the format of unit_types.py, and `sheets/`, sorted by
type. The suggestions need a check by eye.
"""

import pathlib
import sys
from collections import defaultdict

import numpy as np
from bars import match_of, read_json, save_sheets
from PIL import Image, ImageDraw

WIDTH_GAP = 3
COLS, ROWS, CELL = 16, 12, 140
# Labels without a race and without a constant bar width.
FREE = ("creep", "critter", "x")


def scores(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Type names and their ridge scores for z, trained on x with the types y."""
    names, index, counts = np.unique(y, return_inverse=True, return_counts=True)
    target = np.where(index[:, None] == np.arange(len(names)), 1.0, -1.0)
    w = 1 / np.sqrt(counts[index])
    mean = x.mean(0)
    xc = (x - mean) * w[:, None]
    gram = xc.T @ xc + 0.3 * np.eye(x.shape[1]) * np.mean(w**2)
    return names, (z - mean) @ np.linalg.solve(gram, xc.T @ (target * w[:, None]))


def reference(
    bars: dict[str, list], label_files: list[pathlib.Path]
) -> tuple[dict[int, str], dict[str, float]]:
    """Type of each labeled bar id and median bar width of each type.

    Labels of type `unknown`, with `needs_review` or without a bar in `bars` are left out.
    """
    types: dict[int, str] = {}
    widths = defaultdict(list)
    for file in label_files:
        for f, units in read_json(file).items():
            ids = {tuple(b["bar"]): b["id"] for b in bars.get(f, [])}
            for u in units:
                bar = tuple(u["bar"])
                if u["type"] == "unknown" or u["needs_review"] or bar not in ids:
                    continue
                types[ids[bar]] = u["type"]
                widths[u["type"]].append(bar[2] - bar[0])
    return types, {t: float(np.median(v)) for t, v in widths.items()}


def best_type(
    names: np.ndarray, score: np.ndarray, codes: list[str], width: float, widths: dict[str, float]
) -> str:
    free = np.isin(names, FREE)
    in_match = free | np.array([t[:2] in codes for t in names])
    fits = ~free & np.array([abs(widths[t] - width) <= WIDTH_GAP for t in names])
    known = bool((in_match & fits).any())
    mask = in_match & (fits | free) if known else in_match
    return str(names[np.where(mask, score, -np.inf).argmax()]) + "?" * (not known)


def check_codes(codes: dict[str, list[str]], names: np.ndarray) -> None:
    """Raise ValueError for a code without a type in names."""
    races = {t[:2] for t in names if t not in FREE}
    for match, wanted in codes.items():
        if unknown := set(wanted) - races:
            raise ValueError(f"{match}: no reference types for {sorted(unknown)}")


def cell(crop: np.ndarray, bar_id: int, title: str, color: str) -> Image.Image:
    im = Image.new("RGB", (CELL, CELL))
    im.paste(Image.fromarray(crop).resize((CELL - 2, CELL - 2), Image.Resampling.BICUBIC), (1, 1))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, CELL - 1, CELL - 1), outline=color, width=2)
    d.text((3, CELL - 22), str(bar_id), "white", font_size=17, stroke_width=2, stroke_fill="black")
    d.text((3, 2), title[:16], "yellow", font_size=15, stroke_width=2, stroke_fill="black")
    return im


def main() -> None:
    batch, ref, labels = map(pathlib.Path, sys.argv[1:4])
    codes = {m: c.split(",") for m, c in (a.split("=") for a in sys.argv[4:])}
    types, widths = reference(read_json(ref / "health_bars.json"), sorted(labels.glob("*.json")))
    print(len(types), "labeled bars")
    old, new = np.load(ref / "units.npz"), np.load(batch / "units.npz")
    keep = np.isin(old["ids"], list(types))
    known = np.array([types[i] for i in old["ids"][keep].tolist()])
    names, score = scores(old["f"][keep].astype(float), known, new["f"].astype(float))
    check_codes(codes, names)
    images = new["im"]
    row = {i: k for k, i in enumerate(new["ids"].tolist())}

    result = defaultdict(lambda: defaultdict(list))
    for f, found in read_json(batch / "health_bars.json").items():
        match = match_of(f)
        for b in found:
            if match in codes and b["id"] in row:
                width = b["bar"][2] - b["bar"][0]
                kind = best_type(names, score[row[b["id"]]], codes[match], width, widths)
                result[match][kind].append(b["id"])
    lines = []
    for match, by_type in result.items():
        lines.append(f"@{match}")
        cells = []
        for k, t in enumerate(sorted(by_type)):
            lines.append(" ".join([t, *map(str, by_type[t])]))
            color = ("#ff4040", "#40c0ff")[k % 2]
            for j, i in enumerate(by_type[t]):
                cells.append(cell(images[row[i]], i, "" if j else t, color))
        save_sheets(cells, COLS, ROWS, batch / "sheets" / match)
    (batch / "suggested_types.txt").write_text("\n".join(lines) + "\n")
    print(sum(len(v) for d in result.values() for v in d.values()), "suggestions")


if __name__ == "__main__":
    main()
