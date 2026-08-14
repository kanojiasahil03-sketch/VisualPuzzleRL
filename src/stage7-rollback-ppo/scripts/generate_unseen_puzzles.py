from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

STAGE7_GENERATOR_SCRIPT = (
    PROJECT_ROOT
    / "src"
    / "stage7-rollback-ppo"
    / "scripts"
    / "generate_coco_puzzles.py"
)

UNSEEN_ROOT = (
    PROJECT_ROOT
    / "src"
    / "stage7-rollback-ppo"
    / "data"
    / "unseen_test"
)


def load_stage7_generator_helpers():
    spec = importlib.util.spec_from_file_location(
        "stage7_generate_coco",
        STAGE7_GENERATOR_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not load {STAGE7_GENERATOR_SCRIPT}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def generate_one(
    helpers,
    generator,
    name: str,
    image_path: Path,
    seed: int,
):
    output_dir = UNSEEN_ROOT / name / "puzzle"

    if output_dir.exists():
        shutil.rmtree(output_dir)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    print()
    print("=" * 72)
    print(f"Generating unseen puzzle: {name}")
    print(f"Source: {image_path}")
    print(f"Pieces: {generator.NUM_PIECES}")
    print("=" * 72)

    last_error = None

    for attempt in range(helpers.MAX_GENERATION_ATTEMPTS):

        attempt_seed = seed + attempt * 1_000_000

        try:
            metadata = generator.generate_one_puzzle(
                output_dir=output_dir,
                image_path=image_path,
                seed=attempt_seed,
            )

            valid, message = helpers.validate_generated_puzzle(
                metadata=metadata,
                puzzle_dir=output_dir,
                expected_num_pieces=generator.NUM_PIECES,
            )

            if valid:
                print(f"SUCCESS: {message}")
                print(f"Seed: {attempt_seed}")
                print(f"Output: {output_dir}")
                print(
                    f"True edges stored for evaluation only: "
                    f"{len(metadata['true_edges'])}"
                )
                return

            print(
                f"Retry {attempt + 1}: "
                f"{message}"
            )

            shutil.rmtree(
                output_dir,
                ignore_errors=True,
            )

        except RuntimeError as exc:
            last_error = exc

            print(
                f"Retry {attempt + 1}: {exc}"
            )

            shutil.rmtree(
                output_dir,
                ignore_errors=True,
            )

    raise RuntimeError(
        f"Could not generate {name}"
    ) from last_error


def main():

    helpers = load_stage7_generator_helpers()

    # EXACT SAME frozen Stage-6 generator used for Stage-7 dataset.
    generator = helpers.load_stage6_generator()

    tests = [
        (
            "image_01",
            UNSEEN_ROOT / "image_01" / "original.jpg",
            901001,
        ),
        (
            "image_02",
            UNSEEN_ROOT / "image_02" / "original.jpg",
            902001,
        ),
    ]

    print()
    print("Frozen generator NUM_PIECES:", generator.NUM_PIECES)

    for name, image_path, seed in tests:
        generate_one(
            helpers=helpers,
            generator=generator,
            name=name,
            image_path=image_path,
            seed=seed,
        )

    print()
    print("=" * 72)
    print("UNSEEN PUZZLES GENERATED")
    print("=" * 72)


if __name__ == "__main__":
    main()
