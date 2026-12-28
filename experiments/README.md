# Experiments

## Zero-shot unit detection with Grounding DINO

Question: can a pretrained zero-shot detector draw Unit boxes that ease labeling?

Script: `grounding_dino_tiles.py`. Model: `IDEA-Research/grounding-dino-tiny`. Prompt: `a warrior. a creature. a soldier. a character.`

### Warcraft III

Screenshot: `WC3ScrnShot_g_0001_121926_231033_000.png` of `wc3_w3c_1v1_screenshots_set_001/train`, with 9 labeled units. It is in the data folder described in `data/README.md`, not in the repository. The reason is in [Warcraft III images](../README.md#warcraft-iii-images).

| Input | Boxes | Units found |
|---|---|---|
| Full game view | 1 | 0 of 9 |
| 600 px tiles | 10 | 3 of 9 |
| 400 px tiles | 23 | 6 of 9 |

- The other boxes cover trees, rocks, ground, a torch, the cursor and the interface, or repeat a unit.
- With 400 px tiles, unit scores are 0.27 to 0.47. Scores of scenery and the cursor reach 0.41. No score threshold separates them.

### Example: MegaGlest

`megaglest_waterworld.jpg` is a screenshot of MegaGlest, an open-source RTS. It shows 5 units, counted by eye.

`uv run python experiments/grounding_dino_tiles.py experiments/megaglest_waterworld.jpg OUT_PNG`

| Input | Boxes | Units found |
|---|---|---|
| Full game view | 4 | 3 of 5 |
| 600 px tiles | 10 | 5 of 5 |
| 400 px tiles | 11 | 5 of 5 |

Result with 400 px tiles. The numbers are scores.

![Boxes on five units, an animal, a well and two parts of a building](megaglest_waterworld_boxes_400px.jpg)

- The detector finds more of the units than in the Warcraft III screenshot.
- Scores of units and other objects overlap here too. The highest score, 0.39, is on an animal. The highest unit score is 0.36, the same as a building part.

### Conclusion

The detector does not ease labeling of Warcraft III screenshots in this setup. The test covers one Warcraft III screenshot, one model size and no fine-tuning.

### Image license

`megaglest_waterworld.jpg` is `scenarios/waterworld/loading_screen.jpg` of [megaglest-data](https://github.com/MegaGlest/megaglest-data), unchanged. Copyright The Glest Team and The MegaGlest Team, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
`megaglest_waterworld_boxes_400px.jpg` is a crop of it with detection boxes added, under the same license. The MIT license of this repository does not cover either image.
