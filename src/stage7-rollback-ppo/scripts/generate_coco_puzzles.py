"""
Generate Stage 7 training puzzles from COCO images.

The frozen Stage 6 irregular-cut generator is reused without modifying Stage 6.

Each source image is assigned to only one split:
    train
    validation
    test

Generated puzzles are rejected and retried when:
    - any piece is empty;
    - any piece is smaller than 3% of the image;
    - any piece is larger than 18% of the image;
    - image coverage is incomplete;
    - masks overlap;
    - the number of pieces is incorrect.
"""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]

COCO_DIR = PROJECT_ROOT / "data" / "coco" / "val2017"

OUTPUT_ROOT = PROJECT_ROOT / "src" / "stage7-rollback-ppo" / "data" / "coco_puzzles"

STAGE6_GENERATOR_PATH = (
    PROJECT_ROOT / "src" / "stage6_context_graph_rl" / "scripts" / "generate_dataset.py"
)


# Small smoke-test dataset.
NUM_TRAIN_SOURCES = 300
NUM_VALIDATION_SOURCES = 50
NUM_TEST_SOURCES = 50

# Change to these values after inspecting the smoke test:
# NUM_TRAIN_SOURCES = 300
# NUM_VALIDATION_SOURCES = 50
# NUM_TEST_SOURCES = 50


CUTS_PER_TRAIN_SOURCE = 1
CUTS_PER_VALIDATION_SOURCE = 1
CUTS_PER_TEST_SOURCE = 1

SPLIT_SEED = 2026

MIN_PIECE_AREA_RATIO = 0.03
MAX_PIECE_AREA_RATIO = 0.18

MAX_GENERATION_ATTEMPTS = 50


def load_stage6_generator():
    """Load the Stage 6 generator from its Python file."""
    if not STAGE6_GENERATOR_PATH.exists():
        raise FileNotFoundError(f"Stage 6 generator not found: {STAGE6_GENERATOR_PATH}")

    spec = importlib.util.spec_from_file_location(
        "stage6_dataset_generator",
        STAGE6_GENERATOR_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load generator: {STAGE6_GENERATOR_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def collect_coco_images() -> list[Path]:
    """Collect COCO JPG images."""
    if not COCO_DIR.exists():
        raise FileNotFoundError(f"COCO directory not found: {COCO_DIR}")

    images = sorted(COCO_DIR.glob("*.jpg"))

    required = NUM_TRAIN_SOURCES + NUM_VALIDATION_SOURCES + NUM_TEST_SOURCES

    if len(images) < required:
        raise RuntimeError(f"Need at least {required} images, found {len(images)}")

    return images


def split_sources(
    images: list[Path],
) -> tuple[list[Path], list[Path], list[Path]]:
    """
    Split original images before cutting.

    This prevents the same source image from appearing in multiple splits.
    """
    shuffled = list(images)

    rng = random.Random(SPLIT_SEED)
    rng.shuffle(shuffled)

    train_end = NUM_TRAIN_SOURCES
    validation_end = train_end + NUM_VALIDATION_SOURCES
    test_end = validation_end + NUM_TEST_SOURCES

    train_images = shuffled[:train_end]
    validation_images = shuffled[train_end:validation_end]
    test_images = shuffled[validation_end:test_end]

    return train_images, validation_images, test_images


def count_connected_components(mask: np.ndarray) -> int:
    """
    Count 8-connected foreground regions in a binary mask.

    No OpenCV or SciPy is required.
    """
    binary = mask.astype(bool)
    height, width = binary.shape
    visited = np.zeros_like(binary, dtype=bool)

    components = 0

    neighbours = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    for start_y in range(height):
        for start_x in range(width):
            if not binary[start_y, start_x]:
                continue

            if visited[start_y, start_x]:
                continue

            components += 1
            stack = [(start_y, start_x)]
            visited[start_y, start_x] = True

            while stack:
                y, x = stack.pop()

                for dy, dx in neighbours:
                    ny = y + dy
                    nx = x + dx

                    if ny < 0 or ny >= height:
                        continue

                    if nx < 0 or nx >= width:
                        continue

                    if not binary[ny, nx]:
                        continue

                    if visited[ny, nx]:
                        continue

                    visited[ny, nx] = True
                    stack.append((ny, nx))

    return components


def validate_piece_areas(
    metadata: dict,
    puzzle_dir: Path,
) -> tuple[bool, str]:
    """Check that all pieces have reasonable areas."""
    image_width = int(metadata["image_width"])
    image_height = int(metadata["image_height"])
    image_area = image_width * image_height

    if image_area <= 0:
        return False, "invalid image area"

    pieces = metadata.get("pieces", [])

    if len(pieces) != int(metadata["num_pieces"]):
        return False, "piece count does not match metadata"

    area_ratios = []

    for piece in pieces:
        piece_id = int(piece["piece_id"])
        mask_path = puzzle_dir / piece["mask_path"]

        if not mask_path.exists():
            return False, f"missing mask for piece {piece_id}"

        with Image.open(mask_path) as mask_image:
            mask_array = np.asarray(
                mask_image.convert("L"),
                dtype=np.uint8,
            )

        binary_mask = mask_array > 0

        piece_area = int(np.count_nonzero(binary_mask))
        area_ratio = piece_area / image_area

        component_count = count_connected_components(binary_mask)

        if component_count != 1:
            return (
                False,
                f"piece {piece_id} has " f"{component_count} disconnected regions",
            )

        area_ratios.append(area_ratio)

        if piece_area == 0:
            return False, f"piece {piece_id} is empty"

        if area_ratio < MIN_PIECE_AREA_RATIO:
            return (
                False,
                f"piece {piece_id} too small: " f"{area_ratio:.4f}",
            )

        if area_ratio > MAX_PIECE_AREA_RATIO:
            return (
                False,
                f"piece {piece_id} too large: " f"{area_ratio:.4f}",
            )

    total_ratio = float(sum(area_ratios))

    if not np.isclose(total_ratio, 1.0, atol=1e-4):
        return (
            False,
            f"piece areas sum to {total_ratio:.6f}",
        )

    return (
        True,
        f"area range=" f"{min(area_ratios):.4f}-" f"{max(area_ratios):.4f}",
    )


def validate_coverage(metadata: dict) -> tuple[bool, str]:
    """Check complete coverage and absence of overlap."""
    coverage = metadata.get("coverage_stats")

    if not isinstance(coverage, dict):
        return False, "missing coverage statistics"

    missing_pixels = int(coverage.get("missing_pixels", -1))
    overlap_pixels = int(coverage.get("overlap_pixels", -1))
    covered_ratio = float(coverage.get("covered_ratio", 0.0))

    if missing_pixels != 0:
        return False, f"missing pixels: {missing_pixels}"

    if overlap_pixels != 0:
        return False, f"overlap pixels: {overlap_pixels}"

    if not np.isclose(covered_ratio, 1.0, atol=1e-6):
        return False, f"coverage ratio: {covered_ratio:.6f}"

    return True, "coverage valid"


def validate_generated_puzzle(
    metadata: dict,
    puzzle_dir: Path,
    expected_num_pieces: int,
) -> tuple[bool, str]:
    """Run all quality checks."""
    actual_num_pieces = int(metadata.get("num_pieces", -1))

    if actual_num_pieces != expected_num_pieces:
        return (
            False,
            f"incorrect piece count: " f"{actual_num_pieces}",
        )

    coverage_valid, coverage_message = validate_coverage(metadata)

    if not coverage_valid:
        return False, coverage_message

    area_valid, area_message = validate_piece_areas(
        metadata=metadata,
        puzzle_dir=puzzle_dir,
    )

    if not area_valid:
        return False, area_message

    true_edges = metadata.get("true_edges")

    if not isinstance(true_edges, list) or not true_edges:
        return False, "missing true edges"

    return (
        True,
        f"{area_message}, edges={len(true_edges)}",
    )


def generate_split(
    generator,
    split_name: str,
    source_images: list[Path],
    cuts_per_source: int,
    starting_seed: int,
) -> None:
    """Generate one dataset split."""
    split_dir = OUTPUT_ROOT / split_name

    if split_dir.exists():
        shutil.rmtree(split_dir)

    split_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    puzzle_index = 0

    print()
    print("=" * 72)
    print(f"Generating {split_name.upper()}")
    print(f"Sources: {len(source_images)}")
    print(f"Cuts per source: {cuts_per_source}")
    print(f"Expected puzzles: " f"{len(source_images) * cuts_per_source}")
    print("=" * 72)

    for source_index, image_path in enumerate(source_images):
        for cut_index in range(cuts_per_source):
            base_seed = starting_seed + source_index * cuts_per_source + cut_index

            puzzle_name = f"puzzle_{puzzle_index:05d}"
            output_dir = split_dir / puzzle_name

            metadata = None
            successful_seed = None
            validation_message = ""
            last_error = None

            for attempt in range(MAX_GENERATION_ATTEMPTS):
                attempt_seed = base_seed + attempt * 1_000_000

                try:
                    candidate_metadata = generator.generate_one_puzzle(
                        output_dir=output_dir,
                        image_path=image_path,
                        seed=attempt_seed,
                    )

                    valid, validation_message = validate_generated_puzzle(
                        metadata=candidate_metadata,
                        puzzle_dir=output_dir,
                        expected_num_pieces=(generator.NUM_PIECES),
                    )

                    if not valid:
                        print(
                            f"Retrying "
                            f"{split_name}/{puzzle_name}: "
                            f"attempt={attempt + 1}, "
                            f"reason={validation_message}"
                        )

                        shutil.rmtree(
                            output_dir,
                            ignore_errors=True,
                        )
                        continue

                    metadata = candidate_metadata
                    successful_seed = attempt_seed
                    break

                except RuntimeError as error:
                    last_error = error

                    if "Empty piece generated" not in str(error):
                        raise

                    print(
                        f"Retrying "
                        f"{split_name}/{puzzle_name}: "
                        f"attempt={attempt + 1}, "
                        f"reason={error}"
                    )

                    shutil.rmtree(
                        output_dir,
                        ignore_errors=True,
                    )

            if metadata is None or successful_seed is None:
                raise RuntimeError(
                    f"Failed to generate "
                    f"{split_name}/{puzzle_name} "
                    f"after {MAX_GENERATION_ATTEMPTS} attempts. "
                    f"Last result: {validation_message}"
                ) from last_error

            manifest_entries.append(
                {
                    "puzzle": puzzle_name,
                    "source_image": image_path.name,
                    "source_path": str(image_path.relative_to(PROJECT_ROOT)),
                    "cut_index": cut_index,
                    "seed": successful_seed,
                    "num_pieces": metadata["num_pieces"],
                    "num_true_edges": len(metadata["true_edges"]),
                }
            )

            print(
                f"{split_name}/{puzzle_name}: "
                f"source={image_path.name}, "
                f"seed={successful_seed}, "
                f"{validation_message}"
            )

            puzzle_index += 1

    manifest = {
        "split": split_name,
        "num_sources": len(source_images),
        "cuts_per_source": cuts_per_source,
        "num_puzzles": len(manifest_entries),
        "num_pieces_per_puzzle": generator.NUM_PIECES,
        "minimum_piece_area_ratio": (MIN_PIECE_AREA_RATIO),
        "maximum_piece_area_ratio": (MAX_PIECE_AREA_RATIO),
        "source_images": [image.name for image in source_images],
        "puzzles": manifest_entries,
    }

    with open(
        split_dir / "manifest.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=2,
        )


def verify_no_source_leakage() -> None:
    """Check that source images are unique across splits."""
    source_sets = {}

    for split_name in ("train", "validation", "test"):
        manifest_path = OUTPUT_ROOT / split_name / "manifest.json"

        with open(
            manifest_path,
            encoding="utf-8",
        ) as file:
            manifest = json.load(file)

        source_sets[split_name] = set(manifest["source_images"])

    if source_sets["train"] & source_sets["validation"]:
        raise RuntimeError("Train/validation source leakage detected")

    if source_sets["train"] & source_sets["test"]:
        raise RuntimeError("Train/test source leakage detected")

    if source_sets["validation"] & source_sets["test"]:
        raise RuntimeError("Validation/test source leakage detected")

    print()
    print("No source-image leakage detected.")


def main() -> None:
    generator = load_stage6_generator()

    images = collect_coco_images()

    train_images, validation_images, test_images = split_sources(images)

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    generate_split(
        generator=generator,
        split_name="train",
        source_images=train_images,
        cuts_per_source=CUTS_PER_TRAIN_SOURCE,
        starting_seed=100000,
    )

    generate_split(
        generator=generator,
        split_name="validation",
        source_images=validation_images,
        cuts_per_source=CUTS_PER_VALIDATION_SOURCE,
        starting_seed=200000,
    )

    generate_split(
        generator=generator,
        split_name="test",
        source_images=test_images,
        cuts_per_source=CUTS_PER_TEST_SOURCE,
        starting_seed=300000,
    )

    verify_no_source_leakage()

    print()
    print("=" * 72)
    print("STAGE 7 DATASET COMPLETE")
    print("=" * 72)
    print(f"Train puzzles: " f"{len(train_images) * CUTS_PER_TRAIN_SOURCE}")
    print(
        f"Validation puzzles: " f"{len(validation_images) * CUTS_PER_VALIDATION_SOURCE}"
    )
    print(f"Test puzzles: " f"{len(test_images) * CUTS_PER_TEST_SOURCE}")
    print(f"Output: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
