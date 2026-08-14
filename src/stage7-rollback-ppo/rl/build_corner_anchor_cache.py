from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

if str(PERCEPTION_DIR) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_DIR))

from corner_detector import detect_corner


DATA_ROOT = STAGE7_ROOT / "data" / "coco_puzzles"
DEFAULT_OUTPUT_ROOT = (
    STAGE7_ROOT
    / "data"
    / "corner_anchor_cache"
)


def load_piece_records(
    puzzle_dir: Path,
) -> list[dict]:
    metadata_path = puzzle_dir / "metadata.json"

    with open(
        metadata_path,
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    # IMPORTANT:
    # This matches PuzzleDataset exactly.
    pieces = sorted(
        metadata["pieces"],
        key=lambda item: int(item["piece_id"]),
    )

    return pieces


def detect_puzzle_anchor(
    puzzle_dir: Path,
    threshold: float,
    side_tolerance: int,
) -> dict:
    pieces = load_piece_records(
        puzzle_dir
    )

    predictions = []

    for model_piece_index, piece in enumerate(
        pieces
    ):
        source_piece_id = int(
            piece["piece_id"]
        )

        image_path = (
            puzzle_dir
            / piece["piece_image_path"]
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Piece image not found: {image_path}"
            )

        # model_piece_index is what the candidate cache
        # uses because PuzzleDataset stacks pieces in
        # this sorted order.
        prediction = detect_corner(
            image_path=image_path,
            piece_id=model_piece_index,
            threshold=threshold,
            side_tolerance=side_tolerance,
        )

        predictions.append(
            {
                "piece_index": int(
                    model_piece_index
                ),
                "source_piece_id": (
                    source_piece_id
                ),
                "is_corner": bool(
                    prediction.is_corner
                ),
                "corner_type": (
                    prediction.corner_type
                ),
                "corner_score": float(
                    prediction.corner_score
                ),
                "first_side_score": float(
                    prediction.first_side_score
                ),
                "second_side_score": float(
                    prediction.second_side_score
                ),
            }
        )

    predictions.sort(
        key=lambda item: item["corner_score"],
        reverse=True,
    )

    if not predictions:
        raise RuntimeError(
            f"No pieces found in {puzzle_dir}"
        )

    # Always choose the strongest geometric corner
    # candidate.
    #
    # If it does not pass threshold, we still use it
    # as a fallback anchor and explicitly record that.
    best = predictions[0]

    return {
        "puzzle_name": puzzle_dir.name,
        "number_of_pieces": len(pieces),
        "anchor_piece_id": int(
            best["piece_index"]
        ),
        "anchor_source_piece_id": int(
            best["source_piece_id"]
        ),
        "corner_type": best["corner_type"],
        "corner_score": float(
            best["corner_score"]
        ),
        "threshold_passed": bool(
            best["is_corner"]
        ),
        "top_four_candidates": (
            predictions[:4]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        required=True,
        choices=[
            "train",
            "validation",
            "test",
        ],
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.18,
    )

    parser.add_argument(
        "--side-tolerance",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    split_dir = (
        DATA_ROOT
        / args.split
    )

    if not split_dir.exists():
        raise FileNotFoundError(
            f"Split directory not found: {split_dir}"
        )

    puzzle_dirs = sorted(
        path
        for path in split_dir.glob(
            "puzzle_*"
        )
        if (
            path.is_dir()
            and (
                path / "metadata.json"
            ).exists()
        )
    )

    if not puzzle_dirs:
        raise RuntimeError(
            f"No puzzles found in {split_dir}"
        )

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError(
                "--limit must be positive"
            )

        puzzle_dirs = puzzle_dirs[
            : args.limit
        ]

    records = []

    for puzzle_index, puzzle_dir in enumerate(
        puzzle_dirs
    ):
        result = detect_puzzle_anchor(
            puzzle_dir=puzzle_dir,
            threshold=args.threshold,
            side_tolerance=args.side_tolerance,
        )

        result["puzzle_index"] = int(
            puzzle_index
        )

        records.append(result)

        print(
            f"[{puzzle_index + 1:4d}/"
            f"{len(puzzle_dirs):4d}] "
            f"{puzzle_dir.name}: "
            f"anchor={result['anchor_piece_id']} "
            f"type={result['corner_type']} "
            f"score={result['corner_score']:.3f} "
            f"passed={result['threshold_passed']}"
        )

    payload = {
        "schema_version": 1,
        "split": args.split,
        "threshold": float(
            args.threshold
        ),
        "side_tolerance": int(
            args.side_tolerance
        ),
        "ground_truth_usage": "none",
        "number_of_puzzles": len(
            records
        ),
        "puzzles": records,
    }

    if args.output is not None:
        output_path = args.output
    elif args.limit is None:
        output_path = (
            DEFAULT_OUTPUT_ROOT
            / f"{args.split}_anchors.json"
        )
    else:
        output_path = (
            DEFAULT_OUTPUT_ROOT
            / (
                f"{args.split}"
                f"_anchors_limit"
                f"{args.limit}.json"
            )
        )

    output_path = output_path.resolve()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            indent=2,
        )

    passed = sum(
        int(
            record["threshold_passed"]
        )
        for record in records
    )

    print()
    print("=" * 70)
    print(
        f"Saved: {output_path}"
    )
    print(
        f"Puzzles: {len(records)}"
    )
    print(
        f"Threshold-passed anchors: "
        f"{passed}/{len(records)}"
    )
    print(
        f"Fallback anchors: "
        f"{len(records) - passed}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
