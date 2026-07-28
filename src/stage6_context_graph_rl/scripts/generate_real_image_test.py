import random
import shutil
from pathlib import Path

from generate_dataset import (
    NUM_PIECES,
    load_image,
    generate_centres,
    create_irregular_labels,
    save_puzzle,
)


SOURCE_DIR = Path("data/real_image_test/source")
OUTPUT_DIR = Path("data/real_image_test/puzzles")
STARTING_SEED = 40000

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    source_images = sorted(
        path
        for path in SOURCE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )

    if not source_images:
        raise RuntimeError(f"No images found in {SOURCE_DIR}")

    print("=" * 70)
    print("VisualPuzzleRL External Real-Image Test Generator")
    print("=" * 70)
    print(f"Source images:      {len(source_images)}")
    print(f"Pieces per puzzle:  {NUM_PIECES}")
    print(f"Output directory:   {OUTPUT_DIR}")

    # Only delete the external-test puzzles.
    # Training/validation/test data remain untouched.
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for index, image_path in enumerate(source_images):
        seed = STARTING_SEED + index
        puzzle_dir = OUTPUT_DIR / f"puzzle_{index:03d}"

        image = load_image(image_path)

        rng = random.Random(seed)

        centres = generate_centres(
            image.width,
            image.height,
            NUM_PIECES,
            rng,
        )

        labels = create_irregular_labels(
            image.width,
            image.height,
            centres,
            rng,
        )

        metadata = save_puzzle(
            img=image,
            labels=labels,
            output_dir=puzzle_dir,
            source_image_name=image_path.name,
            seed=seed,
        )

        print(
            f"{puzzle_dir.name}: "
            f"source={image_path.name}, "
            f"seed={seed}, "
            f"edges={len(metadata['true_edges'])}"
        )

    print()
    print("=" * 70)
    print("REAL-IMAGE TEST GENERATION COMPLETE")
    print("=" * 70)
    print(f"Generated puzzles: {len(source_images)}")


if __name__ == "__main__":
    main()
