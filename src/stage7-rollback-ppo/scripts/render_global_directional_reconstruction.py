#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image

STAGE7_ROOT = Path(__file__).resolve().parents[1]

RUNS_ROOT = STAGE7_ROOT / "data" / "single_image_runs"


def find_puzzle_dir(run_dir: Path) -> Path:
    candidates = sorted(run_dir.rglob("piece_000.png"))

    if not candidates:
        raise FileNotFoundError(f"Could not find puzzle pieces under {run_dir}")

    return candidates[0].parent


def build_tree(directional_edges):
    children = defaultdict(list)
    incoming = {}

    for edge in directional_edges:
        parent = int(edge["parent_piece"])

        child = int(edge["new_piece"])

        direction = edge["direction"]

        step = int(edge["step"])

        children[parent].append(
            {
                "child": child,
                "direction": direction,
                "step": step,
            }
        )

        incoming[child] = {
            "parent": parent,
            "direction": direction,
        }

    for parent in children:
        children[parent].sort(key=lambda x: x["step"])

    return children, incoming


def compute_subtree_weights(
    anchor,
    children,
):
    @lru_cache(None)
    def weight(node):
        node_children = children.get(node, [])

        if not node_children:
            return 1.0

        return max(
            1.0,
            sum(weight(item["child"]) for item in node_children),
        )

    weight(anchor)

    return weight


def group_offsets(
    group,
    weight_function,
):
    """
    Calculate perpendicular offsets for siblings.

    Larger subtrees receive more room.
    """

    if len(group) == 1:
        return {group[0]["child"]: 0.0}

    weights = [weight_function(item["child"]) for item in group]

    total = sum(weights)

    cursor = -total / 2.0

    offsets = {}

    for item, subtree_weight in zip(
        group,
        weights,
    ):
        centre = cursor + subtree_weight / 2.0

        offsets[item["child"]] = centre

        cursor += subtree_weight

    return offsets


def build_global_layout(
    anchor,
    directional_edges,
):
    """
    Construct the entire directional tree at once.

    The layout respects:
        LEFT  -> x decreases
        RIGHT -> x increases
        UP    -> y decreases
        DOWN  -> y increases

    Multiple children predicted on the same side are
    spread perpendicular to that direction.
    """

    children, incoming = build_tree(directional_edges)

    subtree_weight = compute_subtree_weights(
        anchor,
        children,
    )

    positions = {anchor: (0.0, 0.0)}

    ALONG_DISTANCE = 2.0
    PERPENDICULAR_SPACING = 1.25

    def place_children(parent):
        parent_x, parent_y = positions[parent]

        grouped = defaultdict(list)

        for item in children.get(
            parent,
            [],
        ):
            grouped[item["direction"]].append(item)

        for direction, group in grouped.items():

            offsets = group_offsets(
                group,
                subtree_weight,
            )

            for item in group:
                child = item["child"]

                perpendicular = offsets[child] * PERPENDICULAR_SPACING

                if direction == "RIGHT":
                    child_x = parent_x + ALONG_DISTANCE

                    child_y = parent_y + perpendicular

                elif direction == "LEFT":
                    child_x = parent_x - ALONG_DISTANCE

                    child_y = parent_y + perpendicular

                elif direction == "DOWN":
                    child_x = parent_x + perpendicular

                    child_y = parent_y + ALONG_DISTANCE

                elif direction == "UP":
                    child_x = parent_x + perpendicular

                    child_y = parent_y - ALONG_DISTANCE

                else:
                    raise ValueError(f"Unknown direction: " f"{direction}")

                positions[child] = (
                    child_x,
                    child_y,
                )

                place_children(child)

    place_children(anchor)

    return positions


def load_piece_images(
    puzzle_dir,
    piece_ids,
):
    images = {}

    for piece_id in piece_ids:
        path = puzzle_dir / f"piece_{piece_id:03d}.png"

        if not path.exists():
            raise FileNotFoundError(path)

        images[piece_id] = Image.open(path).convert("RGBA")

    return images


def render(
    puzzle_dir,
    positions,
    output_path,
    visible_pieces=None,
):
    if visible_pieces is None:
        visible_pieces = set(positions.keys())
    else:
        visible_pieces = set(visible_pieces)

    visible_positions = {
        piece_id: position
        for piece_id, position in positions.items()
        if piece_id in visible_pieces
    }

    images = load_piece_images(
        puzzle_dir,
        visible_positions.keys(),
    )

    max_piece_width = max(image.width for image in images.values())

    max_piece_height = max(image.height for image in images.values())

    # One layout unit in pixels.
    unit_x = max_piece_width * 0.65

    unit_y = max_piece_height * 0.65

    pixel_centres = {}

    for piece_id, (
        layout_x,
        layout_y,
    ) in visible_positions.items():

        pixel_centres[piece_id] = (
            layout_x * unit_x,
            layout_y * unit_y,
        )

    min_left = float("inf")
    min_top = float("inf")

    max_right = float("-inf")
    max_bottom = float("-inf")

    for piece_id, (
        centre_x,
        centre_y,
    ) in pixel_centres.items():

        image = images[piece_id]

        left = centre_x - image.width / 2

        top = centre_y - image.height / 2

        right = centre_x + image.width / 2

        bottom = centre_y + image.height / 2

        min_left = min(
            min_left,
            left,
        )

        min_top = min(
            min_top,
            top,
        )

        max_right = max(
            max_right,
            right,
        )

        max_bottom = max(
            max_bottom,
            bottom,
        )

    margin = 50

    canvas_width = int(max_right - min_left + 2 * margin)

    canvas_height = int(max_bottom - min_top + 2 * margin)

    canvas = Image.new(
        "RGBA",
        (
            max(canvas_width, 1),
            max(canvas_height, 1),
        ),
        (255, 255, 255, 255),
    )

    for piece_id in sorted(visible_positions):
        image = images[piece_id]

        centre_x, centre_y = pixel_centres[piece_id]

        paste_x = int(centre_x - image.width / 2 - min_left + margin)

        paste_y = int(centre_y - image.height / 2 - min_top + margin)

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

    layout_path = run_dir / "directional_layout.json"

    if not layout_path.exists():
        raise FileNotFoundError(layout_path)

    data = json.loads(layout_path.read_text())

    anchor = int(data["anchor_piece"])

    directional_edges = data["directional_edges"]

    puzzle_dir = find_puzzle_dir(run_dir)

    positions = build_global_layout(
        anchor,
        directional_edges,
    )

    print()
    print("=" * 72)
    print("GLOBAL DIRECTION-CONSTRAINED LAYOUT")
    print("=" * 72)

    print(f"Anchor: piece {anchor}")

    for edge in directional_edges:
        parent = int(edge["parent_piece"])

        child = int(edge["new_piece"])

        direction = edge["direction"]

        print(
            f"Step {edge['step']:02d}: "
            f"{parent} -> {child} "
            f"{direction:<5} "
            f"position="
            f"({positions[child][0]:+.2f}, "
            f"{positions[child][1]:+.2f})"
        )

    final_path = run_dir / "global_directional_reconstruction.png"

    render(
        puzzle_dir,
        positions,
        final_path,
    )

    steps_dir = run_dir / "global_directional_steps"

    visible = {anchor}

    render(
        puzzle_dir,
        positions,
        steps_dir / "step_anchor.png",
        visible,
    )

    for edge in directional_edges:
        visible.add(int(edge["new_piece"]))

        step = int(edge["step"])

        render(
            puzzle_dir,
            positions,
            steps_dir / f"step_{step:02d}.png",
            visible,
        )

    output_json = run_dir / "global_directional_layout.json"

    output_json.write_text(
        json.dumps(
            {
                "anchor_piece": anchor,
                "positions": {
                    str(piece_id): [
                        float(position[0]),
                        float(position[1]),
                    ]
                    for (
                        piece_id,
                        position,
                    ) in sorted(positions.items())
                },
                "directional_edges": directional_edges,
                "ground_truth_used": False,
                "note": (
                    "Global layout uses only "
                    "PPO-selected edges and "
                    "predicted cardinal directions."
                ),
            },
            indent=2,
        )
    )

    print()
    print("=" * 72)
    print("DONE")
    print("=" * 72)

    print(f"Final image: {final_path}")

    print(f"Step images: {steps_dir}")

    print(f"Layout JSON: {output_json}")

    print("Ground truth was NOT used.")


if __name__ == "__main__":
    main()
