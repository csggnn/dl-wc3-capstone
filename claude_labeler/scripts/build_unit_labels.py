"""Write the unit labels of a batch from type decisions and a color table.

Usage: build_unit_labels.py BATCH_DIR

Reads `health_bars.json`, `types.txt` and `colors.json`, and writes `labels.json`. Boxes set by hand
in an existing `labels.json` are kept.

`colors.json` maps a match to {type or type prefix: color}. The longest key wins. The optional entry
`ids` maps a color to bar ids and overrides the match. A color that ends with `?` sets
`needs_review`.
"""

import pathlib
import sys
from collections import Counter

from bars import Label, match_of, read_json, write_labels
from unit_types import read_batch

NEUTRAL = ("creep", "critter", "x")


def color_of(match: str, bar_id: int, kind: str, table: dict[str, dict]) -> str:
    if kind in NEUTRAL:
        return "neutral"
    for color, ids in table.get("ids", {}).items():
        if bar_id in ids:
            return color
    keys = [k for k in table[match] if kind.startswith(k)]
    return table[match][max(keys, key=len)] if keys else "neutral?"


def main() -> None:
    batch = pathlib.Path(sys.argv[1])
    out = batch / "labels.json"
    done, missing = read_batch(batch)
    if missing:
        sys.exit(f"bars without a decision: {missing}")
    table = read_json(batch / "colors.json")
    old = read_json(out) if out.exists() else {}
    hand = {(f, *u["bar"]): u["box"] for f, us in old.items() for u in us if u["box"]}
    labels: dict[str, list[Label]] = {}
    for f, found in read_json(batch / "health_bars.json").items():
        labels[f] = []
        for b in found:
            if b["id"] not in done:
                continue
            kind, review = done[b["id"]]
            color = color_of(match_of(f), b["id"], kind, table)
            labels[f].append(
                {
                    "bar": b["bar"],
                    "type": kind,
                    "color": color.rstrip("?"),
                    "box": hand.get((f, *b["bar"])),
                    "needs_review": review or color.endswith("?"),
                }
            )
    write_labels(out, labels)
    print(Counter(u["color"] for us in labels.values() for u in us if u["type"] != "x"))


if __name__ == "__main__":
    main()
