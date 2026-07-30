import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def overlay_contact(
    piece_image_path: Path,
    contact_mask_path: Path,
    output_path: Path,
) -> None:
    image = Image.open(piece_image_path).convert("RGBA")
    image_np = np.array(image)

    contact = (
        np.array(Image.open(contact_mask_path).convert("L")) > 0
    )

    if contact.shape != image_np.shape[:2]:
        raise ValueError(
            f"Contact shape {contact.shape} does not match "
            f"image shape {image_np.shape[:2]}"
        )

    result = image_np.copy()

    result[contact, 0] = 255
    result[contact, 1] = 0
    result[contact, 2] = 0
    result[contact, 3] = 255

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--puzzle-dir",
        default="data/ppo_puzzles/test/puzzle_000",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/boundary_contact_overlays",
    )
    args = parser.parse_args()

    puzzle_dir = Path(args.puzzle_dir)
    output_dir = Path(args.output_dir)

    with (puzzle_dir / "metadata.json").open() as file:
        metadata = json.load(file)

    piece_by_id = {
        int(piece["piece_id"]): piece
        for piece in metadata["pieces"]
    }

    for contact in metadata["true_boundary_contacts"]:
        piece_a = int(contact["piece_a"])
        piece_b = int(contact["piece_b"])

        info_a = piece_by_id[piece_a]
        info_b = piece_by_id[piece_b]

        output_a = output_dir / (
            f"edge_{piece_a:03d}_{piece_b:03d}_"
            f"piece_{piece_a:03d}_"
            f"segment_{contact['segment_a']:02d}.png"
        )

        output_b = output_dir / (
            f"edge_{piece_a:03d}_{piece_b:03d}_"
            f"piece_{piece_b:03d}_"
            f"segment_{contact['segment_b']:02d}.png"
        )

        overlay_contact(
            puzzle_dir / info_a["piece_image_path"],
            puzzle_dir / contact["contact_mask_a"],
            output_a,
        )

        overlay_contact(
            puzzle_dir / info_b["piece_image_path"],
            puzzle_dir / contact["contact_mask_b"],
            output_b,
        )

        print(
            f"{piece_a:03d} segment {contact['segment_a']} "
            f"↔ {piece_b:03d} segment {contact['segment_b']}"
        )

    print("\nSaved overlays to:", output_dir)


if __name__ == "__main__":
    main()
