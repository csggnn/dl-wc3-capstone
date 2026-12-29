"""Read the unit type decisions of a batch and check their coverage.

Usage: unit_types.py BATCH_DIR

Reads `types.txt` and `health_bars.json`. Prints the bars without a decision.

Format of `types.txt`:
- `@MATCH` starts a match, e.g. `@E01_M1`.
- `TYPE ID...` assigns a type to bar ids or id ranges, e.g. `OR_grunt 12 20-25`. A range covers the
  bars of its match.
- A `?` after a type or an id sets `needs_review`.
- Type `x` drops a bar without a unit.
- `#` starts a comment.
"""

import pathlib
import sys
from collections import Counter, defaultdict

from bars import is_unit_bar, match_of, read_json

# Unit type and needs_review.
Decision = tuple[str, bool]


def bar_ids(item: str, match: str, matches: dict[int, str]) -> list[int]:
    """Bar ids of an id or an id range."""
    first, _, last = item.partition("-")
    ids = [i for i in range(int(first), int(last or first) + 1) if matches.get(i) == match]
    if not ids:
        raise ValueError(f"{match}: no bar {item}")
    return ids


def read(text: str, matches: dict[int, str]) -> dict[int, Decision]:
    """Decision of each bar id. `matches` maps a bar id to its match."""
    out: dict[int, Decision] = {}
    match = ""
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("@"):
            match = line[1:]
            continue
        name, *items = line.split()
        for item in items:
            for i in bar_ids(item.rstrip("?"), match, matches):
                if i in out:
                    raise ValueError(f"{match}: two decisions for bar {i}")
                out[i] = (name.rstrip("?"), name.endswith("?") or item.endswith("?"))
    return out


def read_batch(batch: pathlib.Path) -> tuple[dict[int, Decision], dict[str, list[int]]]:
    """Decisions of a batch, and the bars without a decision of each match."""
    bars = read_json(batch / "health_bars.json")
    matches = {b["id"]: match_of(f) for f, found in bars.items() for b in found if is_unit_bar(b)}
    done = read((batch / "types.txt").read_text(), matches)
    missing = defaultdict(list)
    for i in sorted(set(matches) - set(done)):
        missing[matches[i]].append(i)
    return done, dict(missing)


if __name__ == "__main__":
    done, missing = read_batch(pathlib.Path(sys.argv[1]))
    print(len(done), "decisions, missing", missing)
    print(Counter(t for t, _ in done.values()).most_common())
