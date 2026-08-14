"""Run truth-free corner detection on one generated puzzle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

sys.path.insert(0, str(PERCEPTION_DIR))

from corner_detector import detect_corner


def true_corner_labels(metadata: dict) -> dict[int, str]:
    """
    Derive labels from bbox only for evaluation.

    These labels are never supplied to the detector.
    """
    image_width = int(metadata["image_width"])
    image_height = int(metadata["image_height"])

    labels = {}

    for piece in metadata["pieces"]:
        piece_id = int(piece["piece_id"])
        x1, y1, x2, y2 = map(int, piece["bbox"])

        touches_left = x1 == 0
        touches_top = y1 == 0
        touches_right = x2 == image_width
        touches_bottom = y2 == image_height

        label = "none"

        if touches_top and touches_left:
            label = "top_left"
        elif touches_top and touches_right:
            label = "top_right"
        elif touches_bottom and touches_left:
            label = "bottom_left"
        elif touches_bottom and touches_right:
            label = "bottom_right"

        labels[piece_id] = label

    return labels


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--puzzle-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.18,
    )

    args = parser.parse_args()

    puzzle_dir = args.puzzle_dir.expanduser().resolve()
    metadata_path = puzzle_dir / "metadata.json"

    if not puzzle_dir.exists():
        raise FileNotFoundError(f"Puzzle folder not found: {puzzle_dir}")

    metadata = json.loads(metadata_path.read_text())
    labels = true_corner_labels(metadata)

    predictions = []

    for image_path in sorted(puzzle_dir.glob("piece_*.png")):
        piece_id = int(image_path.stem.split("_")[-1])

        prediction = detect_corner(
            image_path=image_path,
            piece_id=piece_id,
            threshold=args.threshold,
        )

        predictions.append(prediction)

    predictions.sort(key=lambda item: item.corner_score, reverse=True)

    print()
    print("Truth-free corner predictions")
    print("=" * 90)
    print(
        f"{'piece':<8}"
        f"{'predicted':<16}"
        f"{'score':<10}"
        f"{'true label':<16}"
        f"{'correct':<10}"
        f"{'side scores'}"
    )
    print("-" * 90)

    correct = 0

    for prediction in predictions:
        true_label = labels[prediction.piece_id]
        predicted_label = prediction.corner_type

        is_correct = predicted_label == true_label
        correct += int(is_correct)

        scores = ", ".join(
            f"{side}={score:.3f}"
            for side, score in prediction.side_scores.items()
        )

        print(
            f"{prediction.piece_id:<8}"
            f"{predicted_label:<16}"
            f"{prediction.corner_score:<10.3f}"
            f"{true_label:<16}"
            f"{str(is_correct):<10}"
            f"{scores}"
        )

    print("-" * 90)
    print(f"Exact label accuracy: {correct}/{len(predictions)}")
    print()

    print("Top four anchor candidates:")
    for prediction in predictions[:4]:
        print(
            f"  piece {prediction.piece_id:03d}: "
            f"{prediction.corner_type}, "
            f"score={prediction.corner_score:.3f}"
        )


if __name__ == "__main__":
    main()
