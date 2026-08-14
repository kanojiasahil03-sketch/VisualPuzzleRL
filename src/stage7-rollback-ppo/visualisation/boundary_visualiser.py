"""Visualise ordered contours and extracted boundary segments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

sys.path.insert(0, str(PERCEPTION_DIR))

from boundary_segmenter import extract_piece_segments


SEGMENT_COLOURS = (
    (255, 40, 40, 255),
    (40, 200, 40, 255),
    (40, 100, 255, 255),
    (255, 160, 20, 255),
    (180, 50, 220, 255),
    (20, 200, 200, 255),
    (255, 80, 160, 255),
    (150, 120, 30, 255),
)


def draw_polyline(
    draw: ImageDraw.ImageDraw,
    points: np.ndarray,
    colour: tuple[int, int, int, int],
    width: int,
) -> None:
    if len(points) < 2:
        return

    coordinates = [
        (int(round(point[0])), int(round(point[1])))
        for point in points
    ]

    draw.line(
        coordinates,
        fill=colour,
        width=width,
        joint="curve",
    )


def visualise_piece(
    image_path: Path,
    output_path: Path,
    piece_id: int,
    curvature_threshold: float,
    minimum_points: int,
) -> None:
    image = Image.open(image_path).convert("RGBA")

    _, contour, _, segments = extract_piece_segments(
        image_path=image_path,
        piece_id=piece_id,
        curvature_threshold=curvature_threshold,
        minimum_points=minimum_points,
    )

    # Place the piece over a light background so transparent regions are visible.
    background = Image.new(
        "RGBA",
        image.size,
        (235, 235, 235, 255),
    )
    background.alpha_composite(image)

    draw = ImageDraw.Draw(background)

    # Draw complete ordered contour first.
    draw_polyline(
        draw=draw,
        points=contour,
        colour=(30, 30, 30, 255),
        width=2,
    )

    for segment in segments:
        colour = SEGMENT_COLOURS[
            segment.segment_id % len(SEGMENT_COLOURS)
        ]

        draw_polyline(
            draw=draw,
            points=segment.points,
            colour=colour,
            width=5,
        )

        midpoint = segment.points[len(segment.points) // 2]
        label_position = (
            int(round(midpoint[0])),
            int(round(midpoint[1])),
        )

        radius = 10

        draw.ellipse(
            (
                label_position[0] - radius,
                label_position[1] - radius,
                label_position[0] + radius,
                label_position[1] + radius,
            ),
            fill=(255, 255, 255, 230),
            outline=colour,
            width=2,
        )

        text = str(segment.segment_id)

        draw.text(
            (
                label_position[0] - 3 * len(text),
                label_position[1] - 6,
            ),
            text,
            fill=(0, 0, 0, 255),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    background.convert("RGB").save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--puzzle-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--curvature-threshold",
        type=float,
        default=0.16,
    )

    parser.add_argument(
        "--minimum-points",
        type=int,
        default=12,
    )

    args = parser.parse_args()

    puzzle_dir = args.puzzle_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not puzzle_dir.exists():
        raise FileNotFoundError(puzzle_dir)

    image_paths = sorted(puzzle_dir.glob("piece_*.png"))

    if not image_paths:
        raise RuntimeError(f"No piece images found in {puzzle_dir}")

    for image_path in image_paths:
        piece_id = int(image_path.stem.split("_")[-1])

        output_path = (
            output_dir /
            f"piece_{piece_id:03d}_segments.png"
        )

        visualise_piece(
            image_path=image_path,
            output_path=output_path,
            piece_id=piece_id,
            curvature_threshold=args.curvature_threshold,
            minimum_points=args.minimum_points,
        )

        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
