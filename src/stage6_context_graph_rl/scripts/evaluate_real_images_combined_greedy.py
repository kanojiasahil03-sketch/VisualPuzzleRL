import shutil
import math
from PIL import Image, ImageDraw, ImageFont
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_puzzle_env_combined import MultiPuzzleGymEnv


def get_edge_piece_ids(edge):
    """
    Extract piece IDs from a GraphEdge object.
    Supports several possible GraphEdge layouts.
    """
    for a_name, b_name in [
        ("piece_a", "piece_b"),
        ("piece_id_a", "piece_id_b"),
        ("source", "target"),
        ("node_a", "node_b"),
    ]:
        if hasattr(edge, a_name) and hasattr(edge, b_name):
            return int(getattr(edge, a_name)), int(getattr(edge, b_name))

    # Some GraphEdge objects store the original candidate.
    if hasattr(edge, "candidate"):
        candidate = edge.candidate

        if hasattr(candidate, "piece_a") and hasattr(candidate, "piece_b"):
            return int(candidate.piece_a), int(candidate.piece_b)

    return None


def save_predicted_graph_image(puzzle_dir, graph, output_path):
    """
    Save a visual representation of the predicted adjacency graph.

    Each puzzle piece is shown as a thumbnail.
    Lines represent edges accepted by the greedy system.
    """
    canvas_width = 1200
    canvas_height = 900
    piece_size = 150

    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)

    title = f"Predicted adjacency graph: {puzzle_dir.name}"
    draw.text((30, 20), title, fill="black")

    # Arrange 12 pieces in a 4 x 3 display grid.
    positions = {}

    columns = 4
    rows = 3

    x_spacing = canvas_width // columns
    y_spacing = (canvas_height - 100) // rows

    for piece_id in range(12):
        row = piece_id // columns
        column = piece_id % columns

        center_x = column * x_spacing + x_spacing // 2
        center_y = row * y_spacing + y_spacing // 2 + 70

        positions[piece_id] = (center_x, center_y)

    # Draw accepted graph edges first so pieces appear above the lines.
    for edge in graph.edges:
        ids = get_edge_piece_ids(edge)

        if ids is None:
            continue

        piece_a, piece_b = ids

        if piece_a not in positions or piece_b not in positions:
            continue

        x1, y1 = positions[piece_a]
        x2, y2 = positions[piece_b]

        draw.line(
            (x1, y1, x2, y2),
            fill="red",
            width=5,
        )

    # Paste the individual puzzle pieces.
    for piece_id, (center_x, center_y) in positions.items():
        piece_path = puzzle_dir / f"piece_{piece_id:03d}.png"

        if not piece_path.exists():
            continue

        piece_image = Image.open(piece_path).convert("RGBA")
        piece_image.thumbnail((piece_size, piece_size))

        background = Image.new(
            "RGBA",
            (piece_size, piece_size),
            (235, 235, 235, 255),
        )

        paste_x = (piece_size - piece_image.width) // 2
        paste_y = (piece_size - piece_image.height) // 2

        background.alpha_composite(piece_image, (paste_x, paste_y))

        image_x = center_x - piece_size // 2
        image_y = center_y - piece_size // 2

        canvas.paste(
            background.convert("RGB"),
            (image_x, image_y),
        )

        # Piece border and label.
        draw.rectangle(
            (
                image_x,
                image_y,
                image_x + piece_size,
                image_y + piece_size,
            ),
            outline="black",
            width=3,
        )

        draw.text(
            (image_x + 5, image_y + 5),
            f"P{piece_id}",
            fill="black",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)

    print(f"Saved result image: {output_path}")


def save_ground_truth_reconstruction(puzzle_dir, output_path):
    """
    Reconstruct the puzzle using the original generator coordinates.

    This is a ground-truth/oracle reconstruction because it uses
    bbox positions from metadata.json.
    """
    import json

    metadata_path = puzzle_dir / "metadata.json"

    with metadata_path.open("r") as file:
        metadata = json.load(file)

    canvas_width = int(metadata["image_width"])
    canvas_height = int(metadata["image_height"])

    canvas = Image.new(
        "RGBA",
        (canvas_width, canvas_height),
        (255, 255, 255, 255),
    )

    for piece_info in metadata["pieces"]:
        x1, y1, x2, y2 = map(int, piece_info["bbox"])

        piece_path = puzzle_dir / piece_info["piece_image_path"]
        mask_path = puzzle_dir / piece_info["mask_path"]

        if not piece_path.exists():
            print(f"Missing piece image: {piece_path}")
            continue

        piece_image = Image.open(piece_path).convert("RGBA")

        expected_width = x2 - x1
        expected_height = y2 - y1

        if piece_image.size != (expected_width, expected_height):
            piece_image = piece_image.resize(
                (expected_width, expected_height),
                Image.Resampling.LANCZOS,
            )

        if mask_path.exists():
            mask = Image.open(mask_path).convert("L")

            if mask.size != piece_image.size:
                mask = mask.resize(
                    piece_image.size,
                    Image.Resampling.NEAREST,
                )

            piece_image.putalpha(mask)

        canvas.alpha_composite(piece_image, (x1, y1))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path)

    print(f"Saved ground-truth reconstruction: {output_path}")


def evaluate():
    env = MultiPuzzleGymEnv(
        dataset_dir="data/real_image_test/puzzles",
        top_k=66,
        max_steps=90,
        seed=123,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",
    )

    solved = 0
    total_reward = 0.0
    total_correct = 0
    total_wrong = 0
    total_steps = 0

    puzzle_dirs = list(env.puzzle_dirs)
    output_root = ROOT / "results/real_image_greedy"
    output_root.mkdir(parents=True, exist_ok=True)

    for puzzle_dir in puzzle_dirs:
        puzzle_output_dir = output_root / puzzle_dir.name
        puzzle_output_dir.mkdir(parents=True, exist_ok=True)

        original_path = puzzle_dir / "original.png"

        if original_path.exists():
            shutil.copy2(
                original_path,
                puzzle_output_dir / "before_original.png",
            )

        save_ground_truth_reconstruction(
            puzzle_dir=puzzle_dir,
            output_path=puzzle_output_dir / "ground_truth_reconstructed.png",
        )

        # Force evaluation on one unique puzzle.
        env.puzzle_dirs = [puzzle_dir]

        obs, info = env.reset()

        done = False
        episode_reward = 0.0
        correct = 0
        wrong = 0
        steps = 0
        last_info = info

        while not done:
            mask = env.action_masks()
            base_env = env.current_env

            valid_actions = [index for index, is_valid in enumerate(mask) if is_valid]

            if not valid_actions:
                break

            # Greedy diagnostic:
            # choose the currently valid candidate with the
            # highest non-privileged combined probability.
            action = max(
                valid_actions,
                key=lambda index: float(base_env.combined_probabilities[index]),
            )

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            episode_reward += reward
            steps += 1
            last_info = info

            if info.get("is_true") is True:
                correct += 1
            elif info.get("is_true") is False:
                wrong += 1

        save_predicted_graph_image(
            puzzle_dir=puzzle_dir,
            graph=env.current_env.graph,
            output_path=puzzle_output_dir / "after_predicted_graph.png",
        )

        is_solved = bool(last_info.get("solved", False))

        solved += int(is_solved)
        total_reward += episode_reward
        total_correct += correct
        total_wrong += wrong
        total_steps += steps

        print(
            f"{puzzle_dir.name}: "
            f"solved={is_solved}, "
            f"steps={steps}, "
            f"correct={correct}, "
            f"wrong={wrong}, "
            f"reward={episode_reward:.3f}"
        )

    count = len(puzzle_dirs)

    print("\n===== Combined Greedy Summary =====")
    print("Unique puzzles:", count)
    print("Solved:", solved, "/", count)
    print("Solved rate:", solved / count)
    print("Avg reward:", total_reward / count)
    print("Avg steps:", total_steps / count)
    print("Avg correct:", total_correct / count)
    print("Avg wrong:", total_wrong / count)


if __name__ == "__main__":
    evaluate()
