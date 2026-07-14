import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("data/piecemaker_test")
SIZE_DIR = ROOT / "size-3"

adjacent_path = ROOT / "adjacent.json"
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
    """
    Expands mask in all directions including diagonals.
    radius=2 allows small anti-aliasing/gap tolerance.
    """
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
    a = str(a)
    b = str(b)
    return tuple(sorted((a, b), key=lambda x: int(x)))


def main():
    print("Validating adjacency against actual mask contact...")

    adjacent = load_json(adjacent_path)
    pieces = load_json(pieces_path)
    piece_id_to_mask = load_json(piece_id_to_mask_path)

    # Estimate image size from all bboxes
    image_width = max(int(v[2]) for v in pieces.values())
    image_height = max(int(v[3]) for v in pieces.values())

    print("Canvas size from bboxes:", image_width, "x", image_height)
    print("Piece count:", len(pieces))

    # Load all full-canvas masks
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

    # Metadata edges from adjacent.json
    metadata_edges = set()

    for pid, neighbours in adjacent.items():
        for n in neighbours:
            metadata_edges.add(make_edge(pid, n))

    # Mask-derived touching edges
    mask_edges = set()
    ids = sorted(pieces.keys(), key=lambda x: int(x))

    for i, a in enumerate(ids):
        mask_a = full_masks[a]
        dilated_a = dilate_8_connected(mask_a, radius=2)

        for b in ids[i + 1:]:
            mask_b = full_masks[b]

            # If dilated A touches B, they are neighbours.
            touch_pixels = np.logical_and(dilated_a, mask_b).sum()

            if touch_pixels > 0:
                mask_edges.add(make_edge(a, b))

    missing_from_metadata = mask_edges - metadata_edges
    extra_in_metadata = metadata_edges - mask_edges

    print("\nAdjacency summary")
    print("Edges in metadata:", len(metadata_edges))
    print("Edges from masks:", len(mask_edges))
    print("Mask edges missing from metadata:", len(missing_from_metadata))
    print("Metadata edges not touching masks:", len(extra_in_metadata))

    if missing_from_metadata:
        print("\nMask-derived edges missing from metadata:")
        for e in sorted(missing_from_metadata, key=lambda x: (int(x[0]), int(x[1]))):
            print(" -", e)

    if extra_in_metadata:
        print("\nMetadata edges not detected as touching masks:")
        for e in sorted(extra_in_metadata, key=lambda x: (int(x[0]), int(x[1]))):
            print(" -", e)

    # This check can be strict because generated pieces should touch.
    if not missing_from_metadata and not extra_in_metadata:
        print("\nAdjacency validation PASSED ✅")
    else:
        print("\nAdjacency validation WARNING/FAILED ⚠️")
        print("This may be due to anti-aliased boundaries or diagonal/corner contact.")
        print("We can adjust tolerance if needed.")


if __name__ == "__main__":
    main()