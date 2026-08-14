from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


DATA_ROOT = Path(
    "src/stage7-rollback-ppo/data/coco_puzzles/train"
)

OUTPUT_DIR = Path(
    "src/stage7-rollback-ppo/results/generated_puzzle_visualisations"
)

PUZZLE_NAMES = [
    "puzzle_00000",
    "puzzle_00001",
    "puzzle_00002",
]

THUMB_SIZE = 180
LABEL_HEIGHT = 28
BACKGROUND = (235, 235, 235)
PIECE_BACKGROUND = (210, 210, 210)


def contain_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Resize while preserving aspect ratio."""
    image = image.copy()
    image.thumbnail(size, Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", size, BACKGROUND)

    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2

    if image.mode == "RGBA":
        canvas.paste(image, (x, y), image)
    else:
        canvas.paste(image.convert("RGB"), (x, y))

    return canvas


def make_tile(
    image: Image.Image,
    label: str,
    background=BACKGROUND,
) -> Image.Image:
    canvas = Image.new(
        "RGB",
        (THUMB_SIZE, THUMB_SIZE + LABEL_HEIGHT),
        background,
    )

    fitted = contain_image(image, (THUMB_SIZE, THUMB_SIZE))
    canvas.paste(fitted, (0, 0))

    draw = ImageDraw.Draw(canvas)
    bbox = draw.textbbox((0, 0), label)
    text_width = bbox[2] - bbox[0]

    draw.text(
        ((THUMB_SIZE - text_width) // 2, THUMB_SIZE + 5),
        label,
        fill=(0, 0, 0),
    )

    return canvas


def visualise_puzzle(puzzle_dir: Path, output_path: Path):
    tiles = []

    original = Image.open(puzzle_dir / "original.png")
    debug_regions = Image.open(puzzle_dir / "debug_regions.png")

    tiles.append(make_tile(original, "Original image"))
    tiles.append(make_tile(debug_regions, "Generated regions"))

    piece_paths = sorted(puzzle_dir.glob("piece_*.png"))

    for piece_path in piece_paths:
        piece = Image.open(piece_path).convert("RGBA")
        tiles.append(
            make_tile(
                piece,
                piece_path.stem,
                background=PIECE_BACKGROUND,
            )
        )

    columns = 4
    rows = (len(tiles) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (
            columns * THUMB_SIZE,
            rows * (THUMB_SIZE + LABEL_HEIGHT),
        ),
        BACKGROUND,
    )

    for index, tile in enumerate(tiles):
        x = (index % columns) * THUMB_SIZE
        y = (index // columns) * (THUMB_SIZE + LABEL_HEIGHT)
        sheet.paste(tile, (x, y))

    sheet.save(output_path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for puzzle_name in PUZZLE_NAMES:
        puzzle_dir = DATA_ROOT / puzzle_name

        if not puzzle_dir.exists():
            print(f"Missing: {puzzle_dir}")
            continue

        output_path = OUTPUT_DIR / f"{puzzle_name}_contact_sheet.png"

        visualise_puzzle(
            puzzle_dir=puzzle_dir,
            output_path=output_path,
        )

        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
