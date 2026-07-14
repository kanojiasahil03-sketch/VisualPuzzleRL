import json
import random
from pathlib import Path

import numpy as np
from PIL import Image


INPUT_IMAGE = Path("data/real_images/test.jpg")
OUTPUT_ROOT = Path("data/ppo_puzzles/puzzle_001")
OUTPUT_MASK_DIR = OUTPUT_ROOT / "masks"

NUM_PIECES = 12
SEED = 42


def make_output_dirs():
    OUTPUT_MASK_DIR.mkdir(parents=True, exist_ok=True)


def load_image(path):
    img = Image.open(path).convert("RGB")
    return img


def generate_random_centres(width, height, num_pieces, rng):
    centres = []

    margin_x = int(width * 0.08)
    margin_y = int(height * 0.08)

    for _ in range(num_pieces):
        x = rng.randint(margin_x, width - margin_x - 1)
        y = rng.randint(margin_y, height - margin_y - 1)
        centres.append((x, y))

    return np.array(centres, dtype=np.float32)


def create_irregular_regions(width, height, centres, rng):
    """
    Creates non-lock irregular regions.

    This is based on distance to random centres with added smooth noise.
    It creates scissor-like irregular fragments, not jigsaw locks.
    """
    yy, xx = np.mgrid[0:height, 0:width]

    labels = np.zeros((height, width), dtype=np.int32)
    best_score = np.full((height, width), np.inf, dtype=np.float32)

    for i, (cx, cy) in enumerate(centres):
        dist = (xx - cx) ** 2 + (yy - cy) ** 2

        # Add sinusoidal/random distortion so boundaries are not straight grid cuts.
        freq1 = rng.uniform(0.015, 0.035)
        freq2 = rng.uniform(0.015, 0.035)
        phase1 = rng.uniform(0, 2 * np.pi)
        phase2 = rng.uniform(0, 2 * np.pi)

        noise = (
            900.0 * np.sin(freq1 * xx + phase1) +
            900.0 * np.cos(freq2 * yy + phase2) +
            450.0 * np.sin(freq1 * (xx + yy) + phase1)
        )

        score = dist + noise

        update = score < best_score
        labels[update] = i
        best_score[update] = score[update]

    return labels


def bbox_from_mask(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0 or len(ys) == 0:
        return None

    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1

    return [x1, y1, x2, y2]


def dilate_8_connected(mask, radius=1):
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
    true_edges = []
    ids = sorted(full_masks.keys())

    for i, a in enumerate(ids):
        mask_a = full_masks[a]
        dilated_a = dilate_8_connected(mask_a, radius=1)

        for b in ids[i + 1:]:
            mask_b = full_masks[b]
            touch_pixels = int(np.logical_and(dilated_a, mask_b).sum())

            if touch_pixels > 0:
                true_edges.append([a, b])

    return true_edges


def validate_coverage(full_masks, height, width):
    coverage = np.zeros((height, width), dtype=np.uint16)

    for mask in full_masks.values():
        coverage += mask.astype(np.uint16)

    covered_pixels = int((coverage > 0).sum())
    missing_pixels = int((coverage == 0).sum())
    overlap_pixels = int((coverage > 1).sum())
    total_pixels = height * width

    return {
        "total_pixels": total_pixels,
        "covered_pixels": covered_pixels,
        "missing_pixels": missing_pixels,
        "overlap_pixels": overlap_pixels,
        "covered_ratio": covered_pixels / total_pixels,
        "missing_ratio": missing_pixels / total_pixels,
        "overlap_ratio": overlap_pixels / total_pixels,
    }


def save_piece_masks_and_metadata(img, labels):
    width, height = img.size
    img_np = np.array(img)

    pieces = []
    full_masks = {}

    for pid in range(NUM_PIECES):
        full_mask = labels == pid
        bbox = bbox_from_mask(full_mask)

        if bbox is None:
            raise RuntimeError(f"Piece {pid} has empty mask.")

        x1, y1, x2, y2 = bbox
        local_mask = full_mask[y1:y2, x1:x2]

        mask_name = f"piece_{pid:03d}.bmp"
        mask_path = OUTPUT_MASK_DIR / mask_name

        Image.fromarray((local_mask.astype(np.uint8) * 255)).save(mask_path)

        # Optional visual piece with transparent background
        piece_rgb = img_np[y1:y2, x1:x2].copy()
        alpha = (local_mask.astype(np.uint8) * 255)
        piece_rgba = np.dstack([piece_rgb, alpha])

        piece_img_name = f"piece_{pid:03d}.png"
        Image.fromarray(piece_rgba).save(OUTPUT_ROOT / piece_img_name)

        pieces.append({
            "piece_id": pid,
            "bbox": bbox,
            "mask_path": f"masks/{mask_name}",
            "piece_image_path": piece_img_name
        })

        full_masks[pid] = full_mask

    true_edges = derive_true_edges(full_masks)
    coverage_stats = validate_coverage(full_masks, height, width)

    metadata = {
        "source": "custom_scissor_like_generator",
        "cut_type": "non_interlocking_irregular_regions",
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
            "true_edges_source": "derived_from_mask_contact_radius_1",
            "metadata_not_given_to_policy": True
        }
    }

    with open(OUTPUT_ROOT / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def save_debug_label_image(labels):
    rng = np.random.default_rng(SEED)
    colours = rng.integers(0, 255, size=(NUM_PIECES, 3), dtype=np.uint8)
    label_img = colours[labels]
    Image.fromarray(label_img).save(OUTPUT_ROOT / "debug_regions.png")


def main():
    print("Generating non-lock scissor-like irregular puzzle...")

    rng = random.Random(SEED)

    if OUTPUT_ROOT.exists():
        import shutil
        shutil.rmtree(OUTPUT_ROOT)

    make_output_dirs()

    img = load_image(INPUT_IMAGE)

    # Keep images manageable for training/debugging
    max_width = 700
    if img.width > max_width:
        scale = max_width / img.width
        new_size = (max_width, int(img.height * scale))
        img = img.resize(new_size)

    width, height = img.size

    centres = generate_random_centres(width, height, NUM_PIECES, rng)
    labels = create_irregular_regions(width, height, centres, rng)

    img.save(OUTPUT_ROOT / "original.png")
    save_debug_label_image(labels)

    metadata = save_piece_masks_and_metadata(img, labels)

    print("Saved:", OUTPUT_ROOT)
    print("Image size:", metadata["image_width"], "x", metadata["image_height"])
    print("Pieces:", metadata["num_pieces"])
    print("True edges:", len(metadata["true_edges"]))
    print("Coverage:", metadata["coverage_stats"])

    print("\nFirst 10 true edges:")
    for edge in metadata["true_edges"][:10]:
        print(" ", edge)


if __name__ == "__main__":
    main()