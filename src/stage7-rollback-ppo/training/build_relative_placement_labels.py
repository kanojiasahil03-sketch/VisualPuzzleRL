#!/usr/bin/env python3

import json
import math
from pathlib import Path
from PIL import Image

STAGE7_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = STAGE7_ROOT / "data" / "coco_puzzles"
OUTPUT_ROOT = STAGE7_ROOT / "data" / "relative_placement_labels"


def build_split(split):
    split_root = DATA_ROOT / split

    if not split_root.exists():
        raise FileNotFoundError(split_root)

    puzzle_dirs = sorted(split_root.glob("puzzle_*"))
    samples = []

    for puzzle_dir in puzzle_dirs:
        metadata_path = puzzle_dir / "metadata.json"

        if not metadata_path.exists():
            continue

        metadata = json.loads(metadata_path.read_text())

        pieces = {int(piece["piece_id"]): piece for piece in metadata["pieces"]}

        for edge in metadata["true_edges"]:
            i, j = map(int, edge)

            pi = pieces[i]
            pj = pieces[j]

            xi1, yi1, xi2, yi2 = pi["bbox"]
            xj1, yj1, xj2, yj2 = pj["bbox"]

            wi = xi2 - xi1
            hi = yi2 - yi1

            wj = xj2 - xj1
            hj = yj2 - yj1

            path_i = puzzle_dir / pi["piece_image_path"]
            path_j = puzzle_dir / pj["piece_image_path"]

            # Verify that bbox dimensions match actual PNG dimensions.
            with Image.open(path_i) as img_i:
                if img_i.size != (wi, hi):
                    raise ValueError(
                        f"{puzzle_dir.name} piece {i}: "
                        f"bbox size {(wi, hi)} != PNG size {img_i.size}"
                    )

            with Image.open(path_j) as img_j:
                if img_j.size != (wj, hj):
                    raise ValueError(
                        f"{puzzle_dir.name} piece {j}: "
                        f"bbox size {(wj, hj)} != PNG size {img_j.size}"
                    )

            # Scale that can also be calculated at inference time
            # using only the observed piece sizes.
            diag_i = math.hypot(wi, hi)
            diag_j = math.hypot(wj, hj)

            pair_scale = 0.5 * (diag_i + diag_j)

            # Ground-truth relative translation.
            raw_dx = xj1 - xi1
            raw_dy = yj1 - yi1

            dx = raw_dx / pair_scale
            dy = raw_dy / pair_scale

            # Direction: piece i -> piece j
            samples.append(
                {
                    "puzzle_name": puzzle_dir.name,
                    "piece_i": i,
                    "piece_j": j,
                    "target_dx": dx,
                    "target_dy": dy,
                }
            )

            # Reverse direction: piece j -> piece i
            samples.append(
                {
                    "puzzle_name": puzzle_dir.name,
                    "piece_i": j,
                    "piece_j": i,
                    "target_dx": -dx,
                    "target_dy": -dy,
                }
            )

    output = {
        "schema_version": 1,
        "split": split,
        "target_definition": (
            "ordered top-left crop displacement normalized "
            "by mean pair crop diagonal"
        ),
        "ground_truth_usage": (
            "bbox and true_edges used only to create " "supervised placement labels"
        ),
        "number_of_samples": len(samples),
        "samples": samples,
    }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_ROOT / f"{split}.json"

    output_path.write_text(json.dumps(output, indent=2))

    print()
    print(split.upper())
    print(f"  puzzles: {len(puzzle_dirs)}")
    print(f"  directional samples: {len(samples)}")

    if samples:
        dx_values = [sample["target_dx"] for sample in samples]

        dy_values = [sample["target_dy"] for sample in samples]

        print(f"  dx range: " f"{min(dx_values):.4f} -> " f"{max(dx_values):.4f}")

        print(f"  dy range: " f"{min(dy_values):.4f} -> " f"{max(dy_values):.4f}")

    print(f"  saved: {output_path}")


def main():
    for split in ("train", "validation", "test"):
        build_split(split)


if __name__ == "__main__":
    main()
