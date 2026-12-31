# Claude labeler

Labels Units in Warcraft III screenshots of videos. Each label holds a bounding box, a Unit type and a player color.
Pixel rules find the health bars. SAM 2.1 fits a body box below each bar. Claude assigns types and colors from review sheets. A person reviews the result in CVAT.

Terms are defined in `GLOSSARY.md`. The data folder is described in `data/README.md`.

## Input

- Images of 2560x960 px, cropped to the map area of the game.
- File names contain episode and match, e.g. `BLH_E01_M1_0330.jpg`. The match is `E01_M1`.
- File names are unique in the dataset. Each episode has one folder.

Requires a CUDA GPU. SAM 2.1 and DINOv2 download from the Hugging Face Hub on first use.

## Files

A batch is one labeling run. It covers new episodes, or new images of existing episodes.

`claude_labeler/output/<batch>/` holds the working files. It is not committed.

| File | Content |
|---|---|
| `health_bars.json` | Health bars with an id |
| `sam_boxes.json` | Body box of each bar |
| `units.npz` | Crop and embedding of each bar |
| `suggested_types.txt`, `sheets/` | Suggested types and their review sheets |
| `types.txt` | Type decisions |
| `colors.json` | Player colors of each match |
| `labels.json` | Labels with the boxes set by hand |
| `cvat/` | CVAT import package |
| `review/` | Sheets with boxes |

The dataset folder holds the results:
- `annotations/instances_default.json`: labels of all images, in COCO format.
- `labeler/<batch>.json`: copy of `labels.json`. It is the reference for type suggestions.

## Procedure

```bash
D=~/Projects/dl-wc3-capstone-data/datasets/wc3_blh_full_001
B=claude_labeler/output/my_batch
R=claude_labeler/output/reference
run() { uv run python claude_labeler/scripts/"$@"; }
```

Replace `my_batch` with the name of the batch.

The docstring of each script describes its arguments and file formats.

1. Put the images in `$D/<episode>/`.
2. Find the health bars of the images without labels: `run find_health_bars.py $D $B --skip $D/annotations/instances_default.json --previews`. Inspect `$B/bars/`.
3. Fit the boxes: `run fit_boxes.py $D $B`. An interrupted run resumes.
4. Embed the units: `run embed_units.py $D $B`.
5. Build the reference from the labeled images: `run find_health_bars.py $D $R`, then `run embed_units.py $D $R`.
6. Suggest types: `run suggest_types.py $B $R $D/labeler E18_M1=HU,OR,NU ...`, with the Unit type codes that occur in each match.
7. Inspect every cell of `$B/sheets/`. Write the decisions to `$B/types.txt`, starting from `suggested_types.txt`. `run unit_types.py $B` lists bars without a decision.
8. Write the player colors to `$B/colors.json`. Format: docstring of `build_unit_labels.py`.
9. Build the labels: `run build_unit_labels.py $B`.
10. Inspect the boxes: `run box_sheets.py $D $B <type> ...` for an overview, `run review_boxes.py $D $B <bar id> ...` for pixel rulers. Correct boxes with `run set_boxes.py $B <bar id>=<left>,<top>,<right>,<bottom> ...`.
11. Export: `run export_unit_labels.py $D $B`. Inspect `$B/cvat/previews/`.
12. Review in CVAT. One CVAT project holds the tasks of all batches. Add the labels of `labels.json` that the project does not have. Create a task in the project with `images.zip` and an empty subset, and import `instances_default.json` as COCO 1.0.
13. Export the project, not the task, as COCO 1.0. Check that the export lists all images of `$D/annotations/instances_default.json`. Keep a copy of that file and replace it with the exported one.
14. Copy `$B/labels.json` to `$D/labeler/<batch>.json`.

Heavy steps pause above 88 °C (`thermal.py`).

## Labeling rules

- Buildings are not labeled.
- Neutral animals are `critter`. Hostile neutral units are `creep`. Units that cannot be identified are `unknown`.
- Summoned units and wards are labeled.
- `NU_` marks neutral heroes and mercenaries owned by a player. `NE_druidclaw` is the night elf form and `NE_druidclawbear` the bear form of the Druid of the Claw.
- A box covers the visible body. Parts hidden behind a health bar are often outside the box.
- Units with a hidden body are not labeled or have `needs_review`.
- Corpses, dying units and figures without a health bar are not labeled.
- `needs_review` marks an uncertain type, color or box.

## Limits

- The bar rules are set for the image size, video quality and interface of `wc3_blh_full_001`.
- Bars covered by other bars, text, the cursor or spell effects can be missed, shortened or merged.
- SAM boxes are often wrong when units overlap, when a spell effect covers the unit, and when the body is far from its bar. Bars of flying units can be 200 px or more away from the body.
- Suggested types need a check. For `BLH_E03`, with the other episodes as reference, 117 of 157 suggestions match the final decision.
- `needs_review` does not mark all wrong labels.
- Type corrections made in CVAT are not copied to `labeler/<batch>.json`. Type suggestions use the types from before the review.

## Batch `blh_full_001`

703 images from 27 matches, `BLH_E01` to `BLH_E17`. Types and colors were assigned by Claude (Opus 5.6).

- 6299 boxes with 80 labels, 1570 with `needs_review`. 237 boxes were set by hand.
- A person reviewed `BLH_E01` and `BLH_E02` in CVAT. The other episodes are not reviewed.
- After the review, 507 of 527 boxes in `BLH_E01` and 414 of 416 in `BLH_E02` have the same type, color and position as before.

## Batches `blh_full_002` and `blh_full_003`

Types and colors were assigned by Claude (Opus 5.6). No box is reviewed by a person.

- `blh_full_002`: 131 images, `BLH_E18` to `BLH_E20`, 1058 boxes, 228 with `needs_review`.
- `blh_full_003`: 1400 images, 31 episodes from `BLH_E21` to `BLH_E61`, 11900 boxes, 3117 with `needs_review`.
