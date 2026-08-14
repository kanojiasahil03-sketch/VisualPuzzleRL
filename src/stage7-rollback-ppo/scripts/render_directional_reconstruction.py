#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

sys.path.insert(0, str(PERCEPTION_DIR))

from piece_context_spatial_encoder import FullSpatialContextModel
from relative_placement_model import RelativePlacementHead

SPATIAL_CHECKPOINT = STAGE7_ROOT / "models" / "spatial_context_model_selected.pt"

PLACEMENT_CHECKPOINT = STAGE7_ROOT / "models" / "relative_placement_head_selected.pt"

RUNS_ROOT = STAGE7_ROOT / "data" / "single_image_runs"


def load_piece_for_model(
    piece_path: Path,
    image_size: int = 128,
) -> torch.Tensor:

    with Image.open(piece_path) as image:
        image = image.convert("RGBA")

        image.thumbnail(
            (image_size, image_size),
            Image.Resampling.LANCZOS,
        )

        canvas = Image.new(
            "RGBA",
            (image_size, image_size),
            (0, 0, 0, 0),
        )

        x = (image_size - image.width) // 2

        y = (image_size - image.height) // 2

        canvas.paste(
            image,
            (x, y),
            image,
        )

    array = (
        np.asarray(
            canvas,
            dtype=np.float32,
        )
        / 255.0
    )

    return torch.from_numpy(array).permute(2, 0, 1)


def find_puzzle_dir(
    run_dir: Path,
) -> Path:

    metadata_files = sorted(run_dir.rglob("metadata.json"))

    if not metadata_files:
        raise FileNotFoundError(f"No metadata.json found under {run_dir}")

    return metadata_files[0].parent


def load_frozen_perception(
    device,
):

    checkpoint = torch.load(
        SPATIAL_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model = FullSpatialContextModel(
        input_channels=checkpoint.get(
            "input_channels",
            4,
        ),
        embedding_dim=checkpoint.get(
            "embedding_dim",
            256,
        ),
        spatial_projection_dim=checkpoint.get(
            "spatial_projection_dim",
            32,
        ),
        spatial_interaction_dim=checkpoint.get(
            "spatial_interaction_dim",
            128,
        ),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model


def load_placement_model(
    device,
):

    checkpoint = torch.load(
        PLACEMENT_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model = RelativePlacementHead(
        embedding_dim=checkpoint.get(
            "embedding_dim",
            256,
        ),
        spatial_channels=checkpoint.get(
            "spatial_channels",
            256,
        ),
        spatial_projection_dim=checkpoint.get(
            "spatial_projection_dim",
            32,
        ),
        spatial_feature_dim=checkpoint.get(
            "spatial_feature_dim",
            128,
        ),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    return model


def get_direction(
    dx,
    dy,
):

    if abs(dx) >= abs(dy):

        if dx >= 0:
            return "RIGHT"
        else:
            return "LEFT"

    else:

        if dy >= 0:
            return "DOWN"
        else:
            return "UP"


def direction_step(
    direction,
):

    return {
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
        "UP": (0, -1),
        "DOWN": (0, 1),
    }[direction]


def find_free_position(
    parent_position,
    direction,
    occupied,
):

    sx, sy = direction_step(direction)

    x = parent_position[0] + sx
    y = parent_position[1] + sy

    # If another piece already occupies
    # this grid cell, keep moving in
    # the predicted direction.
    while (x, y) in occupied:
        x += sx
        y += sy

    return x, y


def render_layout(
    puzzle_dir,
    metadata,
    positions,
    output_path,
):

    metadata_by_id = {int(piece["piece_id"]): piece for piece in metadata["pieces"]}

    piece_images = {}

    max_width = 1
    max_height = 1

    for piece_id in positions:

        piece_path = puzzle_dir / metadata_by_id[piece_id]["piece_image_path"]

        image = Image.open(piece_path).convert("RGBA")

        piece_images[piece_id] = image

        max_width = max(
            max_width,
            image.width,
        )

        max_height = max(
            max_height,
            image.height,
        )

    cell_width = max_width + 20

    cell_height = max_height + 20

    margin = 30

    xs = [position[0] for position in positions.values()]

    ys = [position[1] for position in positions.values()]

    min_x = min(xs)
    max_x = max(xs)

    min_y = min(ys)
    max_y = max(ys)

    canvas_width = (max_x - min_x + 1) * cell_width + 2 * margin

    canvas_height = (max_y - min_y + 1) * cell_height + 2 * margin

    canvas = Image.new(
        "RGBA",
        (
            canvas_width,
            canvas_height,
        ),
        (255, 255, 255, 255),
    )

    for piece_id, (
        grid_x,
        grid_y,
    ) in positions.items():

        image = piece_images[piece_id]

        cell_x = margin + (grid_x - min_x) * cell_width

        cell_y = margin + (grid_y - min_y) * cell_height

        paste_x = cell_x + (cell_width - image.width) // 2

        paste_y = cell_y + (cell_height - image.height) // 2

        canvas.alpha_composite(
            image,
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

    for image in piece_images.values():
        image.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        required=True,
    )

    args = parser.parse_args()

    run_dir = RUNS_ROOT / args.run_name

    result_path = run_dir / "result.json"

    if not result_path.exists():
        raise FileNotFoundError(result_path)

    result = json.loads(result_path.read_text())

    puzzle_dir = find_puzzle_dir(run_dir)

    metadata = json.loads((puzzle_dir / "metadata.json").read_text())

    pieces_metadata = sorted(
        metadata["pieces"],
        key=lambda piece: int(piece["piece_id"]),
    )

    piece_paths = [puzzle_dir / piece["piece_image_path"] for piece in pieces_metadata]

    pieces = torch.stack([load_piece_for_model(path) for path in piece_paths])

    raw_sizes = []

    for path in piece_paths:

        with Image.open(path) as image:
            raw_sizes.append(
                (
                    image.width,
                    image.height,
                )
            )

    sizes = torch.tensor(
        raw_sizes,
        dtype=torch.float32,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    print(f"Run: {args.run_name}")

    perception = load_frozen_perception(device)

    placement = load_placement_model(device)

    pieces_device = pieces.to(
        device,
        dtype=torch.float32,
    )

    valid_mask = torch.ones(
        len(piece_paths),
        dtype=torch.bool,
        device=device,
    )

    with torch.inference_mode():

        (
            spatial_features,
            piece_embeddings,
        ) = perception.encode_puzzles(pieces_device.unsqueeze(0))

        (
            contextual_embeddings,
            global_reference,
        ) = perception.context_model(
            piece_embeddings,
            valid_piece_mask=(valid_mask.unsqueeze(0)),
        )

    spatial_features = spatial_features[0]

    contextual_embeddings = contextual_embeddings[0]

    global_reference = global_reference[0]

    anchor = int(result["anchor"]["piece_id"])

    positions = {anchor: (0, 0)}

    occupied = {(0, 0)}

    steps_dir = run_dir / "directional_steps"

    steps_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    render_layout(
        puzzle_dir,
        metadata,
        positions,
        steps_dir / "step_anchor.png",
    )

    directional_edges = []

    print()
    print("=" * 72)

    print("DIRECTIONAL ASSEMBLY")

    print("=" * 72)

    print(f"Anchor piece {anchor}" " at (0, 0)")

    for step, edge in enumerate(result["selected_edges"]):

        a = int(edge["piece_i"])

        b = int(edge["piece_j"])

        if a in positions and b not in positions:

            parent = a
            new_piece = b

        elif b in positions and a not in positions:

            parent = b
            new_piece = a

        else:

            raise RuntimeError(
                f"Step {step}: "
                f"edge {a}-{b} does not "
                "contain exactly one "
                "new piece."
            )

        size_parent = sizes[parent].unsqueeze(0).to(device)

        size_new = sizes[new_piece].unsqueeze(0).to(device)

        with torch.inference_mode():

            prediction = placement(
                contextual_i=(contextual_embeddings[parent].unsqueeze(0)),
                contextual_j=(contextual_embeddings[new_piece].unsqueeze(0)),
                global_reference=(global_reference.unsqueeze(0)),
                spatial_i=(spatial_features[parent].unsqueeze(0)),
                spatial_j=(spatial_features[new_piece].unsqueeze(0)),
                size_i=size_parent,
                size_j=size_new,
            )[0].cpu()

        dx_norm = float(prediction[0])

        dy_norm = float(prediction[1])

        parent_w, parent_h = raw_sizes[parent]

        new_w, new_h = raw_sizes[new_piece]

        parent_diag = math.hypot(
            parent_w,
            parent_h,
        )

        new_diag = math.hypot(
            new_w,
            new_h,
        )

        pair_scale = (parent_diag + new_diag) / 2.0

        # Predicted top-left displacement.
        raw_dx = dx_norm * pair_scale

        raw_dy = dy_norm * pair_scale

        # Convert to centre displacement
        # before deciding side.
        center_dx = raw_dx + 0.5 * (new_w - parent_w)

        center_dy = raw_dy + 0.5 * (new_h - parent_h)

        direction = get_direction(
            center_dx,
            center_dy,
        )

        new_position = find_free_position(
            positions[parent],
            direction,
            occupied,
        )

        positions[new_piece] = new_position

        occupied.add(new_position)

        directional_edges.append(
            {
                "step": step,
                "parent_piece": parent,
                "new_piece": new_piece,
                "direction": direction,
                "predicted_dx_norm": dx_norm,
                "predicted_dy_norm": dy_norm,
                "center_dx_pixels": center_dx,
                "center_dy_pixels": center_dy,
                "grid_position": list(new_position),
            }
        )

        print(
            f"Step {step:02d}: "
            f"{parent} -> "
            f"{new_piece}   "
            f"{direction:<5}   "
            f"center Δ="
            f"({center_dx:+.1f}, "
            f"{center_dy:+.1f}) px   "
            f"grid={new_position}"
        )

        render_layout(
            puzzle_dir,
            metadata,
            positions,
            steps_dir / f"step_{step:02d}.png",
        )

    final_path = run_dir / "directional_reconstruction.png"

    render_layout(
        puzzle_dir,
        metadata,
        positions,
        final_path,
    )

    layout_path = run_dir / "directional_layout.json"

    layout_path.write_text(
        json.dumps(
            {
                "anchor_piece": anchor,
                "grid_positions": {
                    str(piece_id): list(position)
                    for (
                        piece_id,
                        position,
                    ) in sorted(positions.items())
                },
                "directional_edges": directional_edges,
                "note": (
                    "Directions and grid "
                    "positions are predicted "
                    "without ground truth."
                ),
            },
            indent=2,
        )
    )

    print()
    print("=" * 72)

    print("DONE")

    print("=" * 72)

    print(f"Final image: " f"{final_path}")

    print(f"Step images: " f"{steps_dir}")

    print(f"Layout JSON: " f"{layout_path}")

    print("Ground truth was NOT used " "for direction or placement.")


if __name__ == "__main__":
    main()
