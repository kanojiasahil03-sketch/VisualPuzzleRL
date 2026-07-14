import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


SOURCE_ROOT = Path("data/piecemaker_test")
SOURCE_SIZE_DIR = SOURCE_ROOT / "size-3"

OUTPUT_ROOT = Path("data/ppo_puzzles/puzzle_000")
OUTPUT_MASK_DIR = OUTPUT_ROOT / "masks"

index_path = SOURCE_ROOT / "index.json"
pieces_path = SOURCE_SIZE_DIR / "pieces.json"
piece_id_to_mask_path = SOURCE_SIZE_DIR / "piece_id_to_mask.json"
mask_dir = SOURCE_SIZE_DIR / "mask"
original_path = SOURCE_SIZE_DIR / "original-resized-0.jpg"


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_mask(path):
    img = Image.open(path).convert("L")
    arr = np.array(img)
    return arr > 0


def place_mask_on_canvas(mask, bbox, image_height, image_width):
    x1, y1, x2, y2 = map(int, bbox[:4])

    canvas = np.zeros((image_height, image_width), dtype=bool)

    mh, mw = mask.shape
    paste_h = min(mh, image_height - y1)
    paste_w = min(mw, image_width - x1)

    if paste_h <= 0 or paste_w <= 0:
        return canvas

    canvas[y1:y1 + paste_h, x1:x1 + paste_w] = mask[:paste_h, :paste_w]
    return canvas


def dilate_8_connected(mask, radius=2):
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


def make_edge(a, b):
    a = int(a)
    b = int(b)
    return [min(a, b), max(a, b)]


def derive_true_edges_from_masks(pieces, piece_id_to_mask, image_height, image_width):
    full_masks = {}

    for pid, bbox in pieces.items():
        mask_name = piece_id_to_mask[pid]
        mask_path = mask_dir / f"{mask_name}.bmp"

        local_mask = load_mask(mask_path)
        full_mask = place_mask_on_canvas(
            local_mask,
            bbox,
            image_height=image_height,
            image_width=image_width
        )
        full_masks[pid] = full_mask

    true_edges = []
    ids = sorted(pieces.keys(), key=lambda x: int(x))

    for i, a in enumerate(ids):
        mask_a = full_masks[a]
        dilated_a = dilate_8_connected(mask_a, radius=2)

        for b in ids[i + 1:]:
            mask_b = full_masks[b]
            touch_pixels = np.logical_and(dilated_a, mask_b).sum()

            if touch_pixels > 0:
                true_edges.append(make_edge(a, b))

    true_edges = sorted(true_edges, key=lambda e: (e[0], e[1]))
    return true_edges


def main():
    print("Converting piecemaker output to PPO-ready dataset...")

    index = load_json(index_path)
    pieces = load_json(pieces_path)
    piece_id_to_mask = load_json(piece_id_to_mask_path)

    image_width = int(index["image_width"])
    image_height = int(index["image_height"])

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    OUTPUT_MASK_DIR.mkdir(parents=True, exist_ok=True)

    # Copy original image
    output_original = OUTPUT_ROOT / "original.png"
    Image.open(original_path).convert("RGB").save(output_original)

    clean_pieces = []

    for pid_str in sorted(pieces.keys(), key=lambda x: int(x)):
        pid = int(pid_str)
        bbox = list(map(int, pieces[pid_str][:4]))

        mask_name = piece_id_to_mask[pid_str]
        source_mask = mask_dir / f"{mask_name}.bmp"

        target_mask_name = f"piece_{pid:03d}.bmp"
        target_mask = OUTPUT_MASK_DIR / target_mask_name

        shutil.copy(source_mask, target_mask)

        clean_pieces.append({
            "piece_id": pid,
            "bbox": bbox,
            "mask_path": f"masks/{target_mask_name}",
            "source_mask_name": mask_name
        })

    true_edges = derive_true_edges_from_masks(
        pieces=pieces,
        piece_id_to_mask=piece_id_to_mask,
        image_height=image_height,
        image_width=image_width
    )

    metadata = {
        "source": "piecemaker",
        "image_width": image_width,
        "image_height": image_height,
        "num_pieces": len(clean_pieces),
        "original_path": "original.png",
        "pieces": clean_pieces,
        "true_edges": true_edges,
        "notes": {
            "true_edges_source": "derived_from_mask_contact_radius_2",
            "metadata_not_given_to_policy": True
        }
    }

    metadata_path = OUTPUT_ROOT / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print("Saved:", OUTPUT_ROOT)
    print("Original:", output_original)
    print("Metadata:", metadata_path)
    print("Pieces:", len(clean_pieces))
    print("True edges:", len(true_edges))

    print("\nFirst 10 true edges:")
    for edge in true_edges[:10]:
        print(" ", edge)


if __name__ == "__main__":
    main()