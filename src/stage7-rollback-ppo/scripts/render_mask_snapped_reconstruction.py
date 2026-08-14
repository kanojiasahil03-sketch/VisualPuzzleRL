#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

STAGE7_ROOT = Path(__file__).resolve().parents[1]

GEOMETRY_DIR = STAGE7_ROOT / "geometry"
sys.path.insert(0, str(GEOMETRY_DIR))

from directional_mask_snapper import (
    load_alpha_mask,
    snap_piece_pair,
)

RUNS_ROOT = STAGE7_ROOT / "data" / "single_image_runs"


def find_puzzle_dir(run_dir):
    matches = sorted(run_dir.rglob("piece_000.png"))

    if not matches:
        raise FileNotFoundError(f"No puzzle found under {run_dir}")

    return matches[0].parent


def piece_path(
    puzzle_dir,
    piece_id,
):
    return puzzle_dir / f"piece_{piece_id:03d}.png"


def mask_overlap(
    mask_a,
    position_a,
    mask_b,
    position_b,
):
    ax, ay = position_a
    bx, by = position_b

    ha, wa = mask_a.shape
    hb, wb = mask_b.shape

    left = max(ax, bx)
    top = max(ay, by)

    right = min(
        ax + wa,
        bx + wb,
    )

    bottom = min(
        ay + ha,
        by + hb,
    )

    if right <= left or bottom <= top:
        return 0

    a_region = mask_a[
        top - ay : bottom - ay,
        left - ax : right - ax,
    ]

    b_region = mask_b[
        top - by : bottom - by,
        left - bx : right - bx,
    ]

    return int(
        np.logical_and(
            a_region > 0,
            b_region > 0,
        ).sum()
    )


def render_assembly(
    puzzle_dir,
    positions,
    output_path,
):
    images = {}

    for piece_id in positions:
        images[piece_id] = Image.open(
            piece_path(
                puzzle_dir,
                piece_id,
            )
        ).convert("RGBA")

    min_x = min(positions[piece_id][0] for piece_id in positions)

    min_y = min(positions[piece_id][1] for piece_id in positions)

    max_x = max(
        positions[piece_id][0] + images[piece_id].width for piece_id in positions
    )

    max_y = max(
        positions[piece_id][1] + images[piece_id].height for piece_id in positions
    )

    margin = 30

    width = max_x - min_x + 2 * margin

    height = max_y - min_y + 2 * margin

    canvas = Image.new(
        "RGBA",
        (
            max(1, width),
            max(1, height),
        ),
        (255, 255, 255, 255),
    )

    for piece_id in positions:

        x, y = positions[piece_id]

        paste_x = x - min_x + margin

        paste_y = y - min_y + margin

        canvas.alpha_composite(
            images[piece_id],
            (
                paste_x,
                paste_y,
            ),
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    canvas.convert("RGB").save(output_path)

    for image in images.values():
        image.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        required=True,
    )

    args = parser.parse_args()

    run_dir = RUNS_ROOT / args.run_name

    directional_path = run_dir / "directional_layout.json"

    if not directional_path.exists():
        raise FileNotFoundError(directional_path)

    data = json.loads(directional_path.read_text())

    anchor = int(data["anchor_piece"])

    edges = data["directional_edges"]

    puzzle_dir = find_puzzle_dir(run_dir)

    # --------------------------------------------------
    # Observable alpha masks only.
    # --------------------------------------------------

    masks = {}

    for piece_id in range(12):

        masks[piece_id] = load_alpha_mask(
            piece_path(
                puzzle_dir,
                piece_id,
            )
        )

    # Anchor top-left defines coordinate origin.
    positions = {anchor: (0, 0)}

    output_steps = run_dir / "mask_snapped_steps"

    output_steps.mkdir(
        parents=True,
        exist_ok=True,
    )

    render_assembly(
        puzzle_dir,
        positions,
        output_steps / "step_anchor.png",
    )

    snap_records = []

    print()
    print("=" * 76)
    print("MASK-SNAPPED INCREMENTAL ASSEMBLY")
    print("=" * 76)

    print(f"Anchor piece {anchor}: " "(0, 0)")

    for edge in edges:

        step = int(edge["step"])

        parent = int(edge["parent_piece"])

        child = int(edge["new_piece"])

        direction = str(edge["direction"])

        if parent not in positions:
            raise RuntimeError(f"Step {step}: parent " f"{parent} is not placed.")

        if child in positions:
            raise RuntimeError(f"Step {step}: child " f"{child} already placed.")

        snap = snap_piece_pair(
            parent_path=piece_path(
                puzzle_dir,
                parent,
            ),
            child_path=piece_path(
                puzzle_dir,
                child,
            ),
            direction=direction,
        )

        parent_x, parent_y = positions[parent]

        child_position = (
            parent_x + snap.dx,
            parent_y + snap.dy,
        )

        # ----------------------------------------------
        # Check whether this proposed piece overlaps
        # pieces already present in the assembly.
        # This is diagnostic only for now.
        # No GT is used.
        # ----------------------------------------------

        collisions = []

        for other_piece, other_position in positions.items():

            overlap = mask_overlap(
                masks[child],
                child_position,
                masks[other_piece],
                other_position,
            )

            if overlap > 0:
                collisions.append(
                    {
                        "piece": other_piece,
                        "pixels": overlap,
                    }
                )

        positions[child] = child_position

        collision_pixels = sum(item["pixels"] for item in collisions)

        snap_records.append(
            {
                "step": step,
                "parent_piece": parent,
                "new_piece": child,
                "direction": direction,
                "relative_dx": snap.dx,
                "relative_dy": snap.dy,
                "global_x": child_position[0],
                "global_y": child_position[1],
                "contact_pixels": snap.contact_pixels,
                "contact_fraction": snap.contact_fraction,
                "snap_score": snap.score,
                "assembly_overlap_pixels": collision_pixels,
                "collisions": collisions,
            }
        )

        collision_text = (
            "OK" if collision_pixels == 0 else f"COLLISION={collision_pixels}px"
        )

        print(
            f"Step {step:02d}: "
            f"{parent} -> {child} "
            f"{direction:<5} | "
            f"Δ=({snap.dx:+d},"
            f"{snap.dy:+d}) | "
            f"contact="
            f"{snap.contact_fraction:.3f} | "
            f"{collision_text}"
        )

        render_assembly(
            puzzle_dir,
            positions,
            output_steps / f"step_{step:02d}.png",
        )

    final_path = run_dir / "mask_snapped_reconstruction.png"

    render_assembly(
        puzzle_dir,
        positions,
        final_path,
    )

    json_path = run_dir / "mask_snapped_layout.json"

    json_path.write_text(
        json.dumps(
            {
                "anchor_piece": anchor,
                "positions": {
                    str(piece_id): [
                        int(position[0]),
                        int(position[1]),
                    ]
                    for (piece_id, position) in sorted(positions.items())
                },
                "snap_records": snap_records,
                "ground_truth_used": False,
                "note": (
                    "Layout uses PPO-selected "
                    "edges, predicted cardinal "
                    "directions and observable "
                    "RGBA alpha-mask geometry."
                ),
            },
            indent=2,
        )
    )

    print()
    print("=" * 76)
    print("DONE")
    print("=" * 76)

    print(f"Final reconstruction: " f"{final_path}")

    print(f"Step images: " f"{output_steps}")

    print(f"Layout JSON: " f"{json_path}")

    print()
    print("Ground truth was NOT used " "for assembly.")


if __name__ == "__main__":
    main()
