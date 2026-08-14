"""Inspect contour segmentation for generated puzzle pieces."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

sys.path.insert(0, str(PERCEPTION_DIR))

from boundary_segmenter import extract_piece_segments


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--puzzle-dir",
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

    if not puzzle_dir.exists():
        raise FileNotFoundError(puzzle_dir)

    total_segments = 0

    for image_path in sorted(puzzle_dir.glob("piece_*.png")):
        piece_id = int(image_path.stem.split("_")[-1])

        mask, contour, curvature, segments = extract_piece_segments(
            image_path=image_path,
            piece_id=piece_id,
            curvature_threshold=args.curvature_threshold,
            minimum_points=args.minimum_points,
        )

        total_segments += len(segments)

        print()
        print(
            f"piece {piece_id:03d}: "
            f"mask={mask.shape}, "
            f"contour_points={len(contour)}, "
            f"segments={len(segments)}, "
            f"mean_curvature={curvature.mean():.4f}"
        )

        for segment in segments:
            print(
                f"  segment {segment.segment_id:02d}: "
                f"points={segment.point_count:4d}, "
                f"arc={segment.arc_length:7.2f}, "
                f"chord={segment.chord_length:7.2f}, "
                f"straightness={segment.straightness:.3f}, "
                f"orientation={segment.orientation_degrees:7.2f}°, "
                f"mean_curvature={segment.mean_curvature:.4f}"
            )

    print()
    print(f"Total extracted segments: {total_segments}")


if __name__ == "__main__":
    main()
