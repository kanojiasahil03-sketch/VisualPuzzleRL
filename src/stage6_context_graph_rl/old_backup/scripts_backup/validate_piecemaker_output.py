import json
from pathlib import Path


ROOT = Path("data/piecemaker_test")
SIZE_DIR = ROOT / "size-3"

adjacent_path = ROOT / "adjacent.json"
pieces_path = SIZE_DIR / "pieces.json"
piece_id_to_mask_path = SIZE_DIR / "piece_id_to_mask.json"
mask_dir = SIZE_DIR / "mask"


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def main():
    print("Validating piecemaker output...")
    print("Root:", ROOT)

    adjacent = load_json(adjacent_path)
    pieces = load_json(pieces_path)
    piece_id_to_mask = load_json(piece_id_to_mask_path)

    errors = []
    warnings = []

    adj_ids = set(adjacent.keys())
    piece_ids = set(pieces.keys())
    mask_ids = set(piece_id_to_mask.keys())

    print("\nPiece counts")
    print("adjacent.json pieces:", len(adj_ids))
    print("pieces.json pieces:", len(piece_ids))
    print("piece_id_to_mask.json pieces:", len(mask_ids))

    # 1. ID consistency
    if adj_ids != piece_ids:
        errors.append("Piece IDs in adjacent.json and pieces.json do not match.")

    if piece_ids != mask_ids:
        errors.append("Piece IDs in pieces.json and piece_id_to_mask.json do not match.")

    # 2. Check every mask file exists
    for pid, mask_name in piece_id_to_mask.items():
        mask_path = mask_dir / f"{mask_name}.bmp"
        if not mask_path.exists():
            errors.append(f"Missing mask file for piece {pid}: {mask_path}")

    # 3. Check adjacency IDs are valid
    for pid, neighbours in adjacent.items():
        if pid not in piece_ids:
            errors.append(f"Adjacent contains unknown piece ID: {pid}")

        for n in neighbours:
            if n not in piece_ids:
                errors.append(f"Piece {pid} has invalid neighbour {n}")

    # 4. Check adjacency is symmetric
    for pid, neighbours in adjacent.items():
        for n in neighbours:
            reverse_neighbours = adjacent.get(n, [])
            if pid not in reverse_neighbours:
                errors.append(
                    f"Adjacency not symmetric: {pid} lists {n}, but {n} does not list {pid}"
                )

    # 5. Check bbox values
    for pid, values in pieces.items():
        if len(values) < 4:
            errors.append(f"Piece {pid} bbox has fewer than 4 values: {values}")
            continue

        x1, y1, x2, y2 = values[:4]
        if x2 <= x1 or y2 <= y1:
            errors.append(f"Piece {pid} has invalid bbox: {values[:4]}")

        width = x2 - x1
        height = y2 - y1

        if width <= 0 or height <= 0:
            errors.append(f"Piece {pid} has non-positive size.")

        if width < 5 or height < 5:
            warnings.append(f"Piece {pid} is very small: {width}x{height}")

    # 6. Print summary
    print("\nValidation summary")
    print("Errors:", len(errors))
    print("Warnings:", len(warnings))

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(" -", e)

    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(" -", w)

    if not errors:
        print("\nBasic JSON validation PASSED ✅")
    else:
        print("\nBasic JSON validation FAILED ❌")


if __name__ == "__main__":
    main()