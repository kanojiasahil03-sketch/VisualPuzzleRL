from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    boundary = np.zeros_like(mask, dtype=bool)

    boundary[1:, :] |= mask[1:, :] != mask[:-1, :]
    boundary[:-1, :] |= mask[1:, :] != mask[:-1, :]
    boundary[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    boundary[:, :-1] |= mask[:, 1:] != mask[:, :-1]

    return boundary & mask


def dilate_8(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """
    Pure NumPy 8-neighbour binary dilation.
    """
    result = mask.astype(bool).copy()

    for _ in range(radius):
        current = result.copy()

        result[:-1, :] |= current[1:, :]
        result[1:, :] |= current[:-1, :]
        result[:, :-1] |= current[:, 1:]
        result[:, 1:] |= current[:, :-1]

        result[:-1, :-1] |= current[1:, 1:]
        result[1:, 1:] |= current[:-1, :-1]
        result[:-1, 1:] |= current[1:, :-1]
        result[1:, :-1] |= current[:-1, 1:]

    return result


def load_full_masks(
    puzzle_dir: Path,
    metadata: dict,
) -> tuple[dict[int, np.ndarray], dict[int, dict]]:
    """
    Reconstruct every local piece mask in the original image coordinate frame.
    """
    image_height = int(metadata["image_height"])
    image_width = int(metadata["image_width"])

    full_masks: dict[int, np.ndarray] = {}
    piece_info_by_id: dict[int, dict] = {}

    for piece_info in metadata["pieces"]:
        piece_id = int(piece_info["piece_id"])
        x1, y1, x2, y2 = map(int, piece_info["bbox"])

        local_mask_path = puzzle_dir / piece_info["mask_path"]
        local_mask = np.array(Image.open(local_mask_path).convert("L")) > 0

        expected_shape = (y2 - y1, x2 - x1)

        if local_mask.shape != expected_shape:
            raise ValueError(
                f"Piece {piece_id}: mask shape {local_mask.shape} "
                f"does not match bbox shape {expected_shape}."
            )

        full_mask = np.zeros(
            (image_height, image_width),
            dtype=bool,
        )

        full_mask[y1:y2, x1:x2] = local_mask

        full_masks[piece_id] = full_mask
        piece_info_by_id[piece_id] = piece_info

    return full_masks, piece_info_by_id


def crop_to_piece(
    full_contact_mask: np.ndarray,
    bbox: list[int],
) -> np.ndarray:
    x1, y1, x2, y2 = map(int, bbox)
    return full_contact_mask[y1:y2, x1:x2]


def save_binary_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def add_boundary_contacts(
    puzzle_dir: Path,
    dilation_radius: int = 1,
    overwrite: bool = False,
) -> None:
    metadata_path = puzzle_dir / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    with metadata_path.open("r") as file:
        metadata = json.load(file)

    full_masks, pieces = load_full_masks(
        puzzle_dir=puzzle_dir,
        metadata=metadata,
    )

    output_dir = puzzle_dir / "boundary_contacts"

    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    contacts = []

    segment_counter = {int(piece["piece_id"]): 0 for piece in metadata["pieces"]}

    for edge_id, edge in enumerate(metadata["true_edges"]):
        piece_a = int(edge[0])
        piece_b = int(edge[1])

        mask_a = full_masks[piece_a]
        mask_b = full_masks[piece_b]

        # Pixels belonging to A that touch B.
        contact_a_full = np.logical_and(
            mask_a,
            dilate_8(mask_b, radius=dilation_radius),
        )

        # Pixels belonging to B that touch A.
        contact_b_full = np.logical_and(
            mask_b,
            dilate_8(mask_a, radius=dilation_radius),
        )

        contact_a_count = int(contact_a_full.sum())
        contact_b_count = int(contact_b_full.sum())

        contact_pixels = min(
            contact_a_count,
            contact_b_count,
        )

        perimeter_a = int(mask_boundary(mask_a).sum())
        perimeter_b = int(mask_boundary(mask_b).sum())

        smaller_perimeter = min(
            perimeter_a,
            perimeter_b,
        )

        contact_ratio = (
            contact_pixels / smaller_perimeter if smaller_perimeter > 0 else 0.0
        )

        is_meaningful_contact = contact_pixels >= 10 and contact_ratio >= 0.01

        if contact_a_count == 0 or contact_b_count == 0:
            print(f"WARNING: edge {piece_a}-{piece_b} has " f"empty contact region.")

        info_a = pieces[piece_a]
        info_b = pieces[piece_b]

        bbox_a = list(map(int, info_a["bbox"]))
        bbox_b = list(map(int, info_b["bbox"]))

        local_contact_a = crop_to_piece(
            contact_a_full,
            bbox_a,
        )
        local_contact_b = crop_to_piece(
            contact_b_full,
            bbox_b,
        )

        edge_name = f"edge_{piece_a:03d}_{piece_b:03d}"

        path_a = output_dir / f"{edge_name}_piece_{piece_a:03d}.bmp"
        path_b = output_dir / f"{edge_name}_piece_{piece_b:03d}.bmp"

        save_binary_mask(local_contact_a, path_a)
        save_binary_mask(local_contact_b, path_b)

        ax1, ay1, _, _ = bbox_a
        bx1, by1, _, _ = bbox_b

        # Position of B's local origin relative to A's local origin.
        dx_ab = int(bx1 - ax1)
        dy_ab = int(by1 - ay1)

        segment_a = segment_counter[piece_a]
        segment_b = segment_counter[piece_b]

        segment_counter[piece_a] += 1
        segment_counter[piece_b] += 1

        contacts.append(
            {
                "contact_id": edge_id,
                "piece_a": piece_a,
                "piece_b": piece_b,
                "segment_a": segment_a,
                "segment_b": segment_b,
                "contact_mask_a": str(path_a.relative_to(puzzle_dir)),
                "contact_mask_b": str(path_b.relative_to(puzzle_dir)),
                "contact_pixels_a": contact_a_count,
                "contact_pixels_b": contact_b_count,
                "contact_pixels": contact_pixels,
                "perimeter_a": perimeter_a,
                "perimeter_b": perimeter_b,
                "contact_ratio": float(contact_ratio),
                "is_meaningful_contact": bool(is_meaningful_contact),
                "dx_ab": dx_ab,
                "dy_ab": dy_ab,
                "rotation": 0.0,
            }
        )

        print(
            f"{piece_a:03d} ↔ {piece_b:03d} | "
            f"contact pixels=({contact_a_count}, "
            f"{contact_b_count}) | "
            f"translation B relative to A="
            f"({dx_ab}, {dy_ab})"
        )

    metadata["true_boundary_contacts"] = contacts

    metadata.setdefault("notes", {})
    metadata["notes"][
        "boundary_contacts_generated_with"
    ] = "pure_numpy_8_neighbour_contact"
    metadata["notes"]["boundary_contacts_policy_input"] = False
    metadata["notes"]["piece_rotation_fixed"] = True

    backup_path = puzzle_dir / "metadata_before_contacts.json"

    if not backup_path.exists():
        shutil.copy2(metadata_path, backup_path)

    with metadata_path.open("w") as file:
        json.dump(metadata, file, indent=2)

    print("\n===== Complete =====")
    print("Puzzle:", puzzle_dir)
    print("True edges:", len(metadata["true_edges"]))
    print("Boundary contacts:", len(contacts))
    print("Contact masks:", output_dir)
    print("Updated metadata:", metadata_path)
    print("Backup metadata:", backup_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Add pure-NumPy true boundary-contact masks and "
            "relative translations to an existing irregular puzzle."
        )
    )

    parser.add_argument(
        "--puzzle-dir",
        required=True,
    )

    parser.add_argument(
        "--dilation-radius",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    add_boundary_contacts(
        puzzle_dir=Path(args.puzzle_dir),
        dilation_radius=args.dilation_radius,
        overwrite=args.overwrite,
    )
