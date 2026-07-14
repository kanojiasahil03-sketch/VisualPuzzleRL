import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


INPUT_IMAGE = Path("data/real_images/test.jpg")
OUTPUT_ROOT = Path("data/ppo_puzzles/puzzle_001")
OUTPUT_MASK_DIR = OUTPUT_ROOT / "masks"

NUM_PIECES = 12
SEED = 42
MAX_WIDTH = 700


def load_image(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")

    if img.width > MAX_WIDTH:
        scale = MAX_WIDTH / img.width
        img = img.resize((MAX_WIDTH, int(img.height * scale)))

    return img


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
    Creates simulated irregular non-lock cut regions.

    This is not a commercial jigsaw generator:
    - no tabs
    - no holes
    - no locks
    - no grid patches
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


def save_dataset(img, labels):
    width, height = img.size
    img_np = np.array(img)

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    OUTPUT_MASK_DIR.mkdir(parents=True, exist_ok=True)

    img.save(OUTPUT_ROOT / "original.png")

    rng = np.random.default_rng(SEED)
    colours = rng.integers(0, 255, size=(NUM_PIECES, 3), dtype=np.uint8)
    debug_img = colours[labels]
    Image.fromarray(debug_img).save(OUTPUT_ROOT / "debug_regions.png")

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
        Image.fromarray((local_mask.astype(np.uint8) * 255)).save(
            OUTPUT_MASK_DIR / mask_name
        )

        piece_rgb = img_np[y1:y2, x1:x2].copy()
        alpha = local_mask.astype(np.uint8) * 255
        piece_rgba = np.dstack([piece_rgb, alpha])

        piece_img_name = f"piece_{pid:03d}.png"
        Image.fromarray(piece_rgba).save(OUTPUT_ROOT / piece_img_name)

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

    with open(OUTPUT_ROOT / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main():
    print("Generating simulated irregular cut pieces...")

    rng = random.Random(SEED)

    img = load_image(INPUT_IMAGE)
    width, height = img.size

    centres = generate_centres(width, height, NUM_PIECES, rng)
    labels = create_irregular_labels(width, height, centres, rng)

    metadata = save_dataset(img, labels)

    print("Saved:", OUTPUT_ROOT)
    print("Image size:", metadata["image_width"], "x", metadata["image_height"])
    print("Pieces:", metadata["num_pieces"])
    print("True edges:", len(metadata["true_edges"]))
    print("Coverage:", metadata["coverage_stats"])
    print("Debug image:", OUTPUT_ROOT / "debug_regions.png")


if __name__ == "__main__":
    main()