import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


REAL_IMAGE_DIR = Path("data/real_images")
OUTPUT_ROOT = Path("data/ppo_puzzles")

NUM_TRAIN = 150
NUM_VALIDATION = 20
NUM_TEST = 20
NUM_PIECES = 12
MAX_WIDTH = 700


def load_image(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")

    if img.width > MAX_WIDTH:
        scale = MAX_WIDTH / img.width
        img = img.resize((MAX_WIDTH, int(img.height * scale)))

    return img


def get_source_images():
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    files = []

    for ext in exts:
        files.extend(REAL_IMAGE_DIR.glob(ext))

    files = sorted(files)

    if not files:
        raise RuntimeError(f"No images found in {REAL_IMAGE_DIR}")

    return files


def generate_centres(width, height, num_pieces, rng):
    margin_x = int(width * 0.08)
    margin_y = int(height * 0.08)

    centres = []

    for _ in range(num_pieces):
        x = rng.randint(margin_x, width - margin_x - 1)
        y = rng.randint(margin_y, height - margin_y - 1)
        centres.append((x, y))

    return np.array(centres, dtype=np.float32)


def create_irregular_labels(width, height, centres, rng):
    """
    Simulated irregular non-lock scissor-like cut regions.
    No tabs, no holes, no jigsaw locks.
    """
    yy, xx = np.mgrid[0:height, 0:width]

    labels = np.zeros((height, width), dtype=np.int32)
    best_score = np.full((height, width), np.inf, dtype=np.float32)

    for i, (cx, cy) in enumerate(centres):
        dist = (xx - cx) ** 2 + (yy - cy) ** 2

        freq1 = rng.uniform(0.018, 0.045)
        freq2 = rng.uniform(0.018, 0.045)
        phase1 = rng.uniform(0, 2 * np.pi)
        phase2 = rng.uniform(0, 2 * np.pi)

        waviness = (
            1200.0 * np.sin(freq1 * xx + phase1)
            + 1200.0 * np.cos(freq2 * yy + phase2)
            + 650.0 * np.sin(freq1 * (xx + yy) + phase1)
            + 450.0 * np.cos(freq2 * (xx - yy) + phase2)
        )

        score = dist + waviness
        update = score < best_score

        labels[update] = i
        best_score[update] = score[update]

    return labels


def bbox_from_mask(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    ]


def dilate_8(mask, radius=1):
    dilated = mask.copy()

    for _ in range(radius):
        m = dilated.copy()

        dilated[:-1, :] |= m[1:, :]
        dilated[1:, :] |= m[:-1, :]
        dilated[:, :-1] |= m[:, 1:]
        dilated[:, 1:] |= m[:, :-1]

        dilated[:-1, :-1] |= m[1:, 1:]
        dilated[1:, 1:] |= m[:-1, :-1]
        dilated[:-1, 1:] |= m[1:, :-1]
        dilated[1:, :-1] |= m[:-1, 1:]

    return dilated


def derive_true_edges(full_masks):
    ids = sorted(full_masks.keys())
    edges = []

    for i, a in enumerate(ids):
        dilated_a = dilate_8(full_masks[a], radius=1)

        for b in ids[i + 1:]:
            touch = np.logical_and(dilated_a, full_masks[b]).sum()

            if touch > 0:
                edges.append([a, b])

    return edges


def validate_coverage(full_masks, height, width):
    coverage = np.zeros((height, width), dtype=np.uint16)

    for mask in full_masks.values():
        coverage += mask.astype(np.uint16)

    total = height * width

    return {
        "total_pixels": int(total),
        "covered_pixels": int((coverage > 0).sum()),
        "missing_pixels": int((coverage == 0).sum()),
        "overlap_pixels": int((coverage > 1).sum()),
        "covered_ratio": float((coverage > 0).sum() / total),
        "missing_ratio": float((coverage == 0).sum() / total),
        "overlap_ratio": float((coverage > 1).sum() / total),
    }


def save_puzzle(img, labels, output_dir, source_image_name, seed):
    width, height = img.size
    img_np = np.array(img)

    mask_dir = output_dir / "masks"

    if output_dir.exists():
        shutil.rmtree(output_dir)

    mask_dir.mkdir(parents=True, exist_ok=True)

    img.save(output_dir / "original.png")

    rng_np = np.random.default_rng(seed)
    colours = rng_np.integers(0, 255, size=(NUM_PIECES, 3), dtype=np.uint8)
    debug_img = colours[labels]
    Image.fromarray(debug_img).save(output_dir / "debug_regions.png")

    pieces = []
    full_masks = {}

    for pid in range(NUM_PIECES):
        full_mask = labels == pid
        bbox = bbox_from_mask(full_mask)

        if bbox is None:
            raise RuntimeError(f"Empty piece generated: {pid}")

        x1, y1, x2, y2 = bbox
        local_mask = full_mask[y1:y2, x1:x2]

        mask_name = f"piece_{pid:03d}.bmp"
        Image.fromarray((local_mask.astype(np.uint8) * 255)).save(mask_dir / mask_name)

        piece_rgb = img_np[y1:y2, x1:x2].copy()
        alpha = local_mask.astype(np.uint8) * 255
        piece_rgba = np.dstack([piece_rgb, alpha])

        piece_img_name = f"piece_{pid:03d}.png"
        Image.fromarray(piece_rgba).save(output_dir / piece_img_name)

        pieces.append(
            {
                "piece_id": pid,
                "bbox": bbox,
                "mask_path": f"masks/{mask_name}",
                "piece_image_path": piece_img_name,
            }
        )

        full_masks[pid] = full_mask

    true_edges = derive_true_edges(full_masks)
    coverage_stats = validate_coverage(full_masks, height, width)

    metadata = {
        "source": "simulated_irregular_cut_generator",
        "cut_type": "simulated_irregular_non_lock_cut_pieces",
        "source_image": source_image_name,
        "seed": seed,
        "image_width": width,
        "image_height": height,
        "num_pieces": NUM_PIECES,
        "original_path": "original.png",
        "pieces": pieces,
        "true_edges": true_edges,
        "coverage_stats": coverage_stats,
        "notes": {
            "no_jigsaw_locks": True,
            "no_tabs_or_holes": True,
            "no_square_grid_final_claim": True,
            "true_edges_source": "derived_from_mask_contact_radius_1",
            "metadata_not_given_to_policy": True,
        },
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def generate_one_puzzle(output_dir, image_path, seed):
    rng = random.Random(seed)

    img = load_image(image_path)
    width, height = img.size

    centres = generate_centres(width, height, NUM_PIECES, rng)
    labels = create_irregular_labels(width, height, centres, rng)

    metadata = save_puzzle(
        img=img,
        labels=labels,
        output_dir=output_dir,
        source_image_name=image_path.name,
        seed=seed,
    )

    return metadata


def split_source_images(images, seed=42):
    """
    Split source images before generating puzzles.

    The same source image can never appear in more than one split.
    """
    images = list(images)

    rng = random.Random(seed)
    rng.shuffle(images)

    total = len(images)

    if total < 10:
        raise RuntimeError(
            f"Need at least 10 source images for a reliable split, found {total}"
        )

    # Approximately 70% train, 15% validation, 15% test
    num_test_sources = max(5, round(total * 0.15))
    num_val_sources = max(5, round(total * 0.15))

    # Ensure at least one training source remains
    if num_test_sources + num_val_sources >= total:
        num_test_sources = max(2, total // 5)
        num_val_sources = max(2, total // 5)

    test_images = images[:num_test_sources]
    val_images = images[
        num_test_sources:num_test_sources + num_val_sources
    ]
    train_images = images[num_test_sources + num_val_sources:]

    if not train_images:
        raise RuntimeError("No training source images remain after split")

    return train_images, val_images, test_images


def distribute_puzzle_counts(num_sources, requested_puzzles):
    """
    Return how many puzzle cuts should be generated from each source image.

    Example:
        25 sources, 150 puzzles
        -> 6 puzzles per source
    """
    base = requested_puzzles // num_sources
    remainder = requested_puzzles % num_sources

    counts = []

    for index in range(num_sources):
        count = base + (1 if index < remainder else 0)
        counts.append(count)

    return counts


def generate_split(
    split_name,
    source_images,
    total_puzzles,
    starting_seed,
):
    """
    Generate one dataset split using only its assigned source images.
    """
    split_dir = OUTPUT_ROOT / split_name

    if split_dir.exists():
        shutil.rmtree(split_dir)

    split_dir.mkdir(parents=True, exist_ok=True)

    counts = distribute_puzzle_counts(
        num_sources=len(source_images),
        requested_puzzles=total_puzzles,
    )

    puzzle_index = 0

    print()
    print("=" * 70)
    print(f"Generating {split_name.upper()} split")
    print(f"Source images: {len(source_images)}")
    print(f"Total puzzles: {total_puzzles}")
    print("=" * 70)

    manifest = []

    for source_index, image_path in enumerate(source_images):
        puzzles_for_source = counts[source_index]

        for cut_index in range(puzzles_for_source):
            seed = starting_seed + puzzle_index

            output_dir = split_dir / f"puzzle_{puzzle_index:03d}"

            metadata = generate_one_puzzle(
                output_dir=output_dir,
                image_path=image_path,
                seed=seed,
            )

            manifest.append(
                {
                    "puzzle": output_dir.name,
                    "source_image": image_path.name,
                    "seed": seed,
                    "num_pieces": metadata["num_pieces"],
                    "num_true_edges": len(metadata["true_edges"]),
                }
            )

            print(
                f"{split_name}/{output_dir.name}: "
                f"source={image_path.name}, "
                f"seed={seed}, "
                f"edges={len(metadata['true_edges'])}"
            )

            puzzle_index += 1

    with open(split_dir / "manifest.json", "w") as file:
        json.dump(
            {
                "split": split_name,
                "num_sources": len(source_images),
                "num_puzzles": len(manifest),
                "source_images": [path.name for path in source_images],
                "puzzles": manifest,
            },
            file,
            indent=2,
        )


def verify_source_separation():
    """
    Verify that train, validation and test source-image sets are disjoint.
    """
    split_sources = {}

    for split_name in ("train", "validation", "test"):
        manifest_path = OUTPUT_ROOT / split_name / "manifest.json"

        if not manifest_path.exists():
            raise RuntimeError(f"Missing manifest: {manifest_path}")

        with open(manifest_path) as file:
            manifest = json.load(file)

        split_sources[split_name] = set(manifest["source_images"])

    train_val = split_sources["train"] & split_sources["validation"]
    train_test = split_sources["train"] & split_sources["test"]
    val_test = split_sources["validation"] & split_sources["test"]

    print()
    print("=" * 70)
    print("SOURCE SEPARATION CHECK")
    print("=" * 70)

    print(f"Train sources:      {len(split_sources['train'])}")
    print(f"Validation sources: {len(split_sources['validation'])}")
    print(f"Test sources:       {len(split_sources['test'])}")

    leakage_found = False

    if train_val:
        leakage_found = True
        print(f"Train/validation leakage: {sorted(train_val)}")

    if train_test:
        leakage_found = True
        print(f"Train/test leakage: {sorted(train_test)}")

    if val_test:
        leakage_found = True
        print(f"Validation/test leakage: {sorted(val_test)}")

    if leakage_found:
        raise RuntimeError("Source-image leakage detected")

    print("No source-image leakage detected.")


def main():
    dataset_seed = 2026

    # Recommended clean dataset sizes
    num_train_puzzles = 150
    num_validation_puzzles = 20
    num_test_puzzles = 20

    source_images = get_source_images()

    print("=" * 70)
    print("VisualPuzzleRL Leak-Free Dataset Generator")
    print("=" * 70)
    print(f"Source images found: {len(source_images)}")
    print(f"Pieces per puzzle:  {NUM_PIECES}")

    train_images, val_images, test_images = split_source_images(
        source_images,
        seed=dataset_seed,
    )

    print()
    print("SOURCE SPLIT")
    print(f"Training sources:   {len(train_images)}")
    print(f"Validation sources: {len(val_images)}")
    print(f"Test sources:       {len(test_images)}")

    print("\nTraining images:")
    for path in train_images:
        print(f"  {path.name}")

    print("\nValidation images:")
    for path in val_images:
        print(f"  {path.name}")

    print("\nTest images:")
    for path in test_images:
        print(f"  {path.name}")

    generate_split(
        split_name="train",
        source_images=train_images,
        total_puzzles=num_train_puzzles,
        starting_seed=10000,
    )

    generate_split(
        split_name="validation",
        source_images=val_images,
        total_puzzles=num_validation_puzzles,
        starting_seed=20000,
    )

    generate_split(
        split_name="test",
        source_images=test_images,
        total_puzzles=num_test_puzzles,
        starting_seed=30000,
    )

    verify_source_separation()

    print()
    print("=" * 70)
    print("DATASET GENERATION COMPLETE")
    print("=" * 70)
    print(f"Train puzzles:      {num_train_puzzles}")
    print(f"Validation puzzles: {num_validation_puzzles}")
    print(f"Test puzzles:       {num_test_puzzles}")


if __name__ == "__main__":
    main()