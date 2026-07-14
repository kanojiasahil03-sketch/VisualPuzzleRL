import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("data/piecemaker_test")
SIZE_DIR = ROOT / "size-3"

index_path = ROOT / "index.json"
pieces_path = SIZE_DIR / "pieces.json"
piece_id_to_mask_path = SIZE_DIR / "piece_id_to_mask.json"
mask_dir = SIZE_DIR / "mask"


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_mask(path):
    img = Image.open(path).convert("L")
    arr = np.array(img)
    return arr > 0


def main():
    print("Validating masks and pixel coverage...")

    index = load_json(index_path)
    pieces = load_json(pieces_path)
    piece_id_to_mask = load_json(piece_id_to_mask_path)

    image_width = int(index["image_width"])
    image_height = int(index["image_height"])

    print("Image size:", image_width, "x", image_height)
    print("Piece count:", len(pieces))

    errors = []
    warnings = []

    coverage = np.zeros((image_height, image_width), dtype=np.uint16)

    for pid, values in pieces.items():
        mask_name = piece_id_to_mask[pid]
        mask_path = mask_dir / f"{mask_name}.bmp"

        if not mask_path.exists():
            errors.append(f"Missing mask for piece {pid}: {mask_path}")
            continue

        x1, y1, x2, y2 = map(int, values[:4])

        mask = load_mask(mask_path)
        mh, mw = mask.shape

        expected_w = x2 - x1
        expected_h = y2 - y1

        # Some tools store inclusive/exclusive bbox slightly differently.
        # So allow small tolerance.
        if abs(mw - expected_w) > 2 or abs(mh - expected_h) > 2:
            warnings.append(
                f"Piece {pid} mask size {mw}x{mh} differs from bbox size {expected_w}x{expected_h}"
            )

        area = int(mask.sum())

        if area == 0:
            errors.append(f"Piece {pid} mask is empty.")

        if area < 50:
            warnings.append(f"Piece {pid} mask area is very small: {area}")

        # Clip placement area safely
        paste_h = min(mh, image_height - y1)
        paste_w = min(mw, image_width - x1)

        if paste_h <= 0 or paste_w <= 0:
            errors.append(f"Piece {pid} bbox is outside image.")
            continue

        mask_crop = mask[:paste_h, :paste_w]
        coverage[y1:y1 + paste_h, x1:x1 + paste_w] += mask_crop.astype(np.uint16)

    covered_pixels = int((coverage > 0).sum())
    overlap_pixels = int((coverage > 1).sum())
    missing_pixels = int((coverage == 0).sum())
    total_pixels = image_width * image_height

    covered_ratio = covered_pixels / total_pixels
    overlap_ratio = overlap_pixels / total_pixels
    missing_ratio = missing_pixels / total_pixels

    print("\nCoverage summary")
    print("Total pixels:", total_pixels)
    print("Covered pixels:", covered_pixels)
    print("Missing pixels:", missing_pixels)
    print("Overlap pixels:", overlap_pixels)
    print("Covered ratio:", round(covered_ratio, 6))
    print("Missing ratio:", round(missing_ratio, 6))
    print("Overlap ratio:", round(overlap_ratio, 6))

    # Save debug coverage image
    debug_dir = ROOT / "validation_debug"
    debug_dir.mkdir(exist_ok=True)

    coverage_vis = np.zeros((image_height, image_width, 3), dtype=np.uint8)

    # green = covered exactly once
    coverage_vis[coverage == 1] = [0, 255, 0]

    # red = missing
    coverage_vis[coverage == 0] = [255, 0, 0]

    # blue = overlap
    coverage_vis[coverage > 1] = [0, 0, 255]

    Image.fromarray(coverage_vis).save(debug_dir / "coverage_debug.png")
    print("Saved debug image:", debug_dir / "coverage_debug.png")

    # For puzzle cuts, a little missing/overlap can happen due to antialiasing/borders.
    # But large errors are bad.
    if covered_ratio < 0.90:
        errors.append("Coverage ratio is too low. Many pixels are missing.")

    if overlap_ratio > 0.05:
        errors.append("Too many overlapping mask pixels.")

    print("\nValidation summary")
    print("Errors:", len(errors))
    print("Warnings:", len(warnings))

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(" -", e)

    if warnings:
        print("\nWARNINGS:")
        for w in warnings[:20]:
            print(" -", w)
        if len(warnings) > 20:
            print(f" ... and {len(warnings) - 20} more warnings")

    if not errors:
        print("\nMask validation PASSED ✅")
    else:
        print("\nMask validation FAILED ❌")


if __name__ == "__main__":
    main()