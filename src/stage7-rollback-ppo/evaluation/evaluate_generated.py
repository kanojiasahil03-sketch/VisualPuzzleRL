"""Evaluate truth-free corner detection across generated puzzles."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

sys.path.insert(0, str(PERCEPTION_DIR))

from corner_detector import detect_corner


CORNER_TYPES = {
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
}


def get_true_corner_labels(metadata: dict) -> dict[int, str]:
    """
    Derive ground-truth corner labels from bbox for evaluation only.

    These labels are never supplied to the corner detector.
    """
    image_width = int(metadata["image_width"])
    image_height = int(metadata["image_height"])

    labels: dict[int, str] = {}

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


def safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_puzzle(
    puzzle_dir: Path,
    threshold: float,
    side_tolerance: int,
) -> dict:
    metadata_path = puzzle_dir / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata.json: {puzzle_dir}")

    metadata = json.loads(metadata_path.read_text())
    true_labels = get_true_corner_labels(metadata)

    predictions = []

    for image_path in sorted(puzzle_dir.glob("piece_*.png")):
        piece_id = int(image_path.stem.split("_")[-1])

        prediction = detect_corner(
            image_path=image_path,
            piece_id=piece_id,
            threshold=threshold,
            side_tolerance=side_tolerance,
        )

        predictions.append(prediction)

    if not predictions:
        raise RuntimeError(f"No piece images found in {puzzle_dir}")

    predictions.sort(
        key=lambda prediction: prediction.corner_score,
        reverse=True,
    )

    tp = 0
    fp = 0
    fn = 0
    tn = 0
    exact_correct = 0
    corner_type_correct = 0
    predicted_corner_count = 0
    true_corner_count = 0

    failures = []

    for prediction in predictions:
        true_label = true_labels.get(prediction.piece_id, "none")
        predicted_label = prediction.corner_type

        true_is_corner = true_label in CORNER_TYPES
        predicted_is_corner = predicted_label in CORNER_TYPES

        true_corner_count += int(true_is_corner)
        predicted_corner_count += int(predicted_is_corner)

        if true_is_corner and predicted_is_corner:
            tp += 1
        elif not true_is_corner and predicted_is_corner:
            fp += 1
        elif true_is_corner and not predicted_is_corner:
            fn += 1
        else:
            tn += 1

        exact_match = predicted_label == true_label
        exact_correct += int(exact_match)

        if true_is_corner and predicted_label == true_label:
            corner_type_correct += 1

        if not exact_match:
            failures.append(
                {
                    "piece_id": prediction.piece_id,
                    "predicted": predicted_label,
                    "true": true_label,
                    "score": prediction.corner_score,
                    "side_scores": prediction.side_scores,
                }
            )

    true_corner_ids = {
        piece_id
        for piece_id, label in true_labels.items()
        if label in CORNER_TYPES
    }

    top_1_piece = predictions[0]
    top_1_anchor_correct = (
        top_1_piece.piece_id in true_corner_ids
        and top_1_piece.corner_type == true_labels[top_1_piece.piece_id]
    )

    # Generated rectangular puzzles normally contain four corners.
    top_k = min(4, len(predictions))
    top_4_ids = {
        prediction.piece_id
        for prediction in predictions[:top_k]
    }

    all_true_corners_in_top_4 = true_corner_ids.issubset(top_4_ids)

    top_4_corner_recall = safe_divide(
        len(true_corner_ids.intersection(top_4_ids)),
        len(true_corner_ids),
    )

    return {
        "puzzle": puzzle_dir.name,
        "pieces": len(predictions),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "exact_correct": exact_correct,
        "true_corner_count": true_corner_count,
        "predicted_corner_count": predicted_corner_count,
        "corner_type_correct": corner_type_correct,
        "top_1_anchor_correct": top_1_anchor_correct,
        "all_true_corners_in_top_4": all_true_corners_in_top_4,
        "top_4_corner_recall": top_4_corner_recall,
        "failures": failures,
    }


def find_puzzle_directories(dataset_dir: Path) -> list[Path]:
    puzzle_dirs = []

    for path in sorted(dataset_dir.iterdir()):
        if path.is_dir() and (path / "metadata.json").exists():
            puzzle_dirs.append(path)

    return puzzle_dirs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 7 truth-free corner detection."
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Folder containing puzzle_XXX directories.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--side-tolerance",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--show-failures",
        action="store_true",
    )

    args = parser.parse_args()

    dataset_dir = args.dataset_dir.expanduser().resolve()

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")

    puzzle_dirs = find_puzzle_directories(dataset_dir)

    if not puzzle_dirs:
        raise RuntimeError(
            f"No puzzle folders containing metadata.json found in {dataset_dir}"
        )

    results = []

    for index, puzzle_dir in enumerate(puzzle_dirs, start=1):
        result = evaluate_puzzle(
            puzzle_dir=puzzle_dir,
            threshold=args.threshold,
            side_tolerance=args.side_tolerance,
        )

        results.append(result)

        status = (
            "PASS"
            if not result["failures"]
            else f"{len(result['failures'])} errors"
        )

        print(
            f"[{index:03d}/{len(puzzle_dirs):03d}] "
            f"{puzzle_dir.name}: {status}, "
            f"top1={result['top_1_anchor_correct']}, "
            f"top4={result['all_true_corners_in_top_4']}"
        )

    totals = Counter()

    for result in results:
        for key in (
            "pieces",
            "tp",
            "fp",
            "fn",
            "tn",
            "exact_correct",
            "true_corner_count",
            "predicted_corner_count",
            "corner_type_correct",
        ):
            totals[key] += result[key]

    corner_precision = safe_divide(
        totals["tp"],
        totals["tp"] + totals["fp"],
    )

    corner_recall = safe_divide(
        totals["tp"],
        totals["tp"] + totals["fn"],
    )

    corner_f1 = safe_divide(
        2 * corner_precision * corner_recall,
        corner_precision + corner_recall,
    )

    exact_label_accuracy = safe_divide(
        totals["exact_correct"],
        totals["pieces"],
    )

    corner_type_accuracy = safe_divide(
        totals["corner_type_correct"],
        totals["true_corner_count"],
    )

    top_1_anchor_accuracy = safe_divide(
        sum(result["top_1_anchor_correct"] for result in results),
        len(results),
    )

    top_4_complete_accuracy = safe_divide(
        sum(result["all_true_corners_in_top_4"] for result in results),
        len(results),
    )

    mean_top_4_corner_recall = safe_divide(
        sum(result["top_4_corner_recall"] for result in results),
        len(results),
    )

    puzzles_with_errors = [
        result for result in results if result["failures"]
    ]

    print()
    print("=" * 72)
    print("GENERATED PUZZLE CORNER-DETECTION EVALUATION")
    print("=" * 72)
    print(f"Dataset:                    {dataset_dir}")
    print(f"Threshold:                  {args.threshold:.3f}")
    print(f"Side tolerance:             {args.side_tolerance}")
    print(f"Puzzles:                    {len(results)}")
    print(f"Pieces:                     {totals['pieces']}")
    print(f"True corner pieces:         {totals['true_corner_count']}")
    print(f"Predicted corner pieces:    {totals['predicted_corner_count']}")
    print()
    print(f"True positives:             {totals['tp']}")
    print(f"False positives:            {totals['fp']}")
    print(f"False negatives:            {totals['fn']}")
    print(f"True negatives:             {totals['tn']}")
    print()
    print(f"Corner precision:           {corner_precision:.4f}")
    print(f"Corner recall:              {corner_recall:.4f}")
    print(f"Corner F1:                  {corner_f1:.4f}")
    print(f"Corner-type accuracy:       {corner_type_accuracy:.4f}")
    print(f"Exact piece-label accuracy: {exact_label_accuracy:.4f}")
    print()
    print(f"Top-1 anchor accuracy:      {top_1_anchor_accuracy:.4f}")
    print(f"All corners in top 4:       {top_4_complete_accuracy:.4f}")
    print(f"Mean top-4 corner recall:   {mean_top_4_corner_recall:.4f}")
    print(f"Puzzles with errors:        {len(puzzles_with_errors)}")
    print("=" * 72)

    if args.show_failures and puzzles_with_errors:
        print()
        print("FAILURE DETAILS")
        print("-" * 72)

        for result in puzzles_with_errors:
            print(f"\n{result['puzzle']}:")

            for failure in result["failures"]:
                scores = ", ".join(
                    f"{side}={score:.3f}"
                    for side, score in failure["side_scores"].items()
                )

                print(
                    f"  piece {failure['piece_id']:03d}: "
                    f"predicted={failure['predicted']}, "
                    f"true={failure['true']}, "
                    f"score={failure['score']:.3f}, "
                    f"{scores}"
                )


if __name__ == "__main__":
    main()
