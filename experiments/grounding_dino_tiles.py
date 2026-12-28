"""Detect units with Grounding DINO on a full screenshot and on tiles of 600 px and 400 px.

Usage: uv run python experiments/grounding_dino_tiles.py IMAGE OUT_PNG

OUT_PNG stacks the results: full screenshot, 600 px tiles, 400 px tiles.
"""

import sys

import torch
from PIL import Image, ImageDraw
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = "IDEA-Research/grounding-dino-tiny"
PROMPT = "a warrior. a creature. a soldier. a character."  # Each phrase ends with a period.
THRESHOLD, TEXT_THRESHOLD = 0.25, 0.2
NMS_IOU = 0.5
# Vertical range of the game view, as fractions of the height. The interface is outside.
VIEW_TOP, VIEW_BOTTOM = 0.045, 0.73
TILE_STEP = 0.75  # fraction of the tile size


def tile_boxes(width: int, top: int, bottom: int, size: int | None) -> list[tuple[int, ...]]:
    """Tiles that cover the game view. Without a size, one tile covers all of it.

    A tile is cut to the game view where the view is smaller than the size.
    """
    if size is None:
        return [(0, top, width, bottom)]
    step = int(size * TILE_STEP)
    tile_width, tile_height = min(size, width), min(size, bottom - top)
    xs = sorted({min(x, width - tile_width) for x in range(0, width, step)})
    ys = sorted({min(y, bottom - tile_height) for y in range(top, bottom, step)})
    return [(x, y, x + tile_width, y + tile_height) for y in ys for x in xs]


def main() -> None:
    source, target = sys.argv[1:3]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(device)
    image = Image.open(source).convert("RGB")
    top, bottom = int(image.height * VIEW_TOP), int(image.height * VIEW_BOTTOM)

    def detect(tile: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        """Boxes in screenshot pixels, and their scores."""
        x0, y0, x1, y1 = tile
        crop = image.crop((x0, y0, x1, y1))
        inputs = processor(images=crop, text=PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[crop.size[::-1]],
        )[0]
        return result["boxes"].cpu() + torch.tensor([x0, y0, x0, y0]), result["scores"].cpu()

    sheet = Image.new("RGB", (image.width, 3 * (bottom - top)))
    for row, size in enumerate((None, 600, 400)):
        tiles = tile_boxes(image.width, top, bottom, size)
        found = [detect(tile) for tile in tiles]
        boxes, scores = torch.cat([b for b, _ in found]), torch.cat([s for _, s in found])
        keep = nms(boxes, scores, NMS_IOU)
        kept = [round(s, 2) for s in scores[keep].tolist()]
        print("tile", size, "tiles", len(tiles), "boxes", len(kept), kept)
        preview = image.copy()
        draw = ImageDraw.Draw(preview)
        for box, score in zip(boxes[keep].tolist(), kept, strict=True):
            draw.rectangle(box, outline="red", width=3)
            draw.text((box[0], box[1] - 12), f"{score:.2f}", fill="yellow")
        sheet.paste(preview.crop((0, top, image.width, bottom)), (0, row * (bottom - top)))
    sheet.save(target, format="PNG")


if __name__ == "__main__":
    main()
