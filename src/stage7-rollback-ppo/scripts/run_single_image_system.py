from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from collections import defaultdict, deque
from dataclasses import asdict, is_dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image
from sb3_contrib import MaskablePPO


# ============================================================
# PATHS
# ============================================================

THIS_FILE = Path(__file__).resolve()
STAGE7_ROOT = THIS_FILE.parents[1]
PROJECT_ROOT = THIS_FILE.parents[3]

TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"
RL_DIR = STAGE7_ROOT / "rl"

for directory in (
    TRAINING_DIR,
    PERCEPTION_DIR,
    RL_DIR,
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


from puzzle_dataset import PuzzleDataset
from spatial_candidate_edge_extractor import (
    SpatialCandidateEdgeExtractor,
)
from corner_detector import detect_corner
from component_growth_env import ComponentGrowthEnv


GENERATOR_SCRIPT = (
    STAGE7_ROOT
    / "scripts"
    / "generate_coco_puzzles.py"
)

SPATIAL_CHECKPOINT = (
    STAGE7_ROOT
    / "models"
    / "spatial_context_model_selected.pt"
)


# ============================================================
# FIND BEST PPO MODEL
# ============================================================

def find_ppo_model() -> Path:

    possible = [
        STAGE7_ROOT
        / "models"
        / "component_growth_ppo_mlp_baseline_selected.zip",

        STAGE7_ROOT
        / "models"
        / "component_growth_ppo_epochs5_ent001_40960_steps.zip",

        STAGE7_ROOT
        / "models"
        / "component_growth_ppo_epochs5_40960_steps.zip",
    ]

    for path in possible:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find the selected PPO model.\n"
        "Expected one of:\n"
        + "\n".join(str(p) for p in possible)
    )


# ============================================================
# LOAD SAME GENERATOR USED FOR TRAINING
# ============================================================

def load_generator_helpers():

    spec = importlib.util.spec_from_file_location(
        "stage7_generation_helpers",
        GENERATOR_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot load generator script: {GENERATOR_SCRIPT}"
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    return module


# ============================================================
# STEP 1 — GENERATE IRREGULAR PUZZLE
# ============================================================

def generate_puzzle(
    image_path: Path,
    output_dir: Path,
    seed: int,
):

    helpers = load_generator_helpers()

    generator = helpers.load_stage6_generator()

    if int(generator.NUM_PIECES) != 12:
        raise RuntimeError(
            f"Expected 12 pieces, generator uses "
            f"{generator.NUM_PIECES}"
        )

    last_error = None

    for attempt in range(
        helpers.MAX_GENERATION_ATTEMPTS
    ):

        attempt_seed = (
            seed + attempt * 1_000_000
        )

        shutil.rmtree(
            output_dir,
            ignore_errors=True,
        )

        try:

            metadata = generator.generate_one_puzzle(
                output_dir=output_dir,
                image_path=image_path,
                seed=attempt_seed,
            )

            valid, message = (
                helpers.validate_generated_puzzle(
                    metadata=metadata,
                    puzzle_dir=output_dir,
                    expected_num_pieces=12,
                )
            )

            if valid:

                print(
                    f"  Generation seed: {attempt_seed}"
                )
                print(
                    f"  Validation: {message}"
                )

                return metadata

            print(
                f"  Retry {attempt + 1}: {message}"
            )

        except RuntimeError as exc:

            last_error = exc

            print(
                f"  Retry {attempt + 1}: {exc}"
            )

    raise RuntimeError(
        "Could not generate a valid puzzle."
    ) from last_error


# ============================================================
# STEP 2 — LOAD PIECES USING SAME CNN PREPROCESSING
# ============================================================

def load_piece_tensors(
    puzzle_dir: Path,
    image_size: int = 128,
):

    piece_paths = sorted(
        puzzle_dir.glob("piece_*.png")
    )

    if len(piece_paths) != 12:
        raise RuntimeError(
            f"Expected 12 PNG pieces, "
            f"found {len(piece_paths)}"
        )

    # Reuse the exact piece preprocessing function
    # from PuzzleDataset.
    loader = PuzzleDataset.__new__(
        PuzzleDataset
    )

    loader.image_size = image_size

    tensors = []

    for path in piece_paths:
        tensors.append(
            loader._load_piece(path)
        )

    pieces = torch.stack(tensors)

    valid_mask = torch.ones(
        pieces.shape[0],
        dtype=torch.bool,
    )

    return (
        piece_paths,
        pieces,
        valid_mask,
    )


# ============================================================
# STEP 3 — FROZEN CNN / SPATIAL PERCEPTION
# ============================================================

def extract_candidates(
    pieces: torch.Tensor,
    valid_mask: torch.Tensor,
    device: str,
):

    extractor = (
        SpatialCandidateEdgeExtractor(
            checkpoint_path=SPATIAL_CHECKPOINT,
            top_k=50,
            device=device,
        )
    )

    candidate_objects = extractor.extract(
        pieces=pieces,
        valid_piece_mask=valid_mask,
    )

    candidates = [
        candidate.to_dict()
        for candidate in candidate_objects
    ]

    if len(candidates) != 50:
        raise RuntimeError(
            f"Expected 50 candidates, "
            f"got {len(candidates)}"
        )

    return candidates


# ============================================================
# STEP 4 — CORNER DETECTION
# ============================================================

def prediction_to_dict(prediction):

    if is_dataclass(prediction):
        return asdict(prediction)

    if hasattr(prediction, "__dict__"):
        return vars(prediction)

    return {}


def detect_anchor(
    piece_paths: list[Path],
):

    predictions = []

    threshold = 0.18

    for piece_id, path in enumerate(
        piece_paths
    ):

        prediction = detect_corner(
            image_path=path,
            piece_id=piece_id,
            threshold=threshold,
            side_tolerance=3,
        )

        data = prediction_to_dict(
            prediction
        )

        score = float(
            data.get(
                "corner_score",
                data.get("score", 0.0),
            )
        )

        is_corner = bool(
            data.get(
                "is_corner",
                score >= threshold,
            )
        )

        corner_type = data.get(
            "corner_type",
            data.get("type", "unknown"),
        )

        predictions.append(
            {
                "piece_id": piece_id,
                "score": score,
                "is_corner": is_corner,
                "corner_type": str(
                    corner_type
                ),
            }
        )

    passed = [
        item
        for item in predictions
        if item["is_corner"]
    ]

    pool = (
        passed
        if passed
        else predictions
    )

    anchor = max(
        pool,
        key=lambda item: item["score"],
    )

    return anchor, predictions


# ============================================================
# ACTION MASK HELPER
# ============================================================

def get_action_mask(env):

    if hasattr(env, "action_masks"):
        return np.asarray(
            env.action_masks(),
            dtype=bool,
        )

    if hasattr(env, "get_action_masks"):
        return np.asarray(
            env.get_action_masks(),
            dtype=bool,
        )

    raise AttributeError(
        "Environment has no action mask method."
    )


# ============================================================
# STEP 5 — FROZEN PPO
# ============================================================

def run_ppo(
    candidates,
    anchor_piece_id: int,
    model_path: Path,
    device: str,
):

    # IMPORTANT:
    #
    # Ground truth is deliberately EMPTY here.
    #
    # PPO inference does not receive true adjacency.
    # Reward is irrelevant because we are not training.
    #
    env = ComponentGrowthEnv(
        candidates=candidates,
        true_edges=None,
        number_of_pieces=12,
        anchor_piece_id=anchor_piece_id,
        max_steps=24,
    )

    model = MaskablePPO.load(
        model_path,
        device=device,
    )

    obs, info = env.reset()

    selected = []

    step = 0

    while True:

        mask = get_action_mask(env)

        if not mask.any():
            print(
                "  No valid actions remain."
            )
            break

        action, _ = model.predict(
            obs,
            action_masks=mask,
            deterministic=True,
        )

        action = int(
            np.asarray(action).item()
        )

        candidate = candidates[action]

        edge = tuple(
            sorted(
                (
                    int(candidate["piece_i"]),
                    int(candidate["piece_j"]),
                )
            )
        )

        print(
            f"  Step {step:02d}: "
            f"{edge[0]}-{edge[1]}  "
            f"p={float(candidate['probability']):.4f}  "
            f"rank={int(candidate['rank'])}"
        )

        selected.append(
            {
                "step": step,
                "action": action,
                "piece_i": edge[0],
                "piece_j": edge[1],
                "probability": float(
                    candidate["probability"]
                ),
                "rank": int(
                    candidate["rank"]
                ),
            }
        )

        (
            obs,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        step += 1

        if terminated or truncated:
            break

    return selected, env


# ============================================================
# EVALUATION — ONLY AFTER PPO FINISHES
# ============================================================

def normalise_true_edges(metadata):

    result = set()

    for edge in metadata["true_edges"]:

        if isinstance(edge, dict):
            a = int(edge["piece_i"])
            b = int(edge["piece_j"])

        else:
            a = int(edge[0])
            b = int(edge[1])

        result.add(
            tuple(sorted((a, b)))
        )

    return result


def evaluate_predictions(
    selected,
    metadata,
):

    predicted = {
        tuple(
            sorted(
                (
                    item["piece_i"],
                    item["piece_j"],
                )
            )
        )
        for item in selected
    }

    true_edges = normalise_true_edges(
        metadata
    )

    correct = predicted & true_edges
    wrong = predicted - true_edges
    missed = true_edges - predicted

    tp = len(correct)
    fp = len(wrong)
    fn = len(missed)

    precision = (
        tp / (tp + fp)
        if tp + fp
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall
        else 0.0
    )

    backbone_accuracy = (
        tp / len(predicted)
        if predicted
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "backbone_accuracy": (
            backbone_accuracy
        ),
        "correct_edges": sorted(correct),
        "wrong_edges": sorted(wrong),
    }


# ============================================================
# SIMPLE TREE LAYOUT FOR VISUALISATION
# ============================================================

def tree_positions(
    number_of_pieces,
    edges,
    root,
):

    graph = defaultdict(list)

    for a, b in edges:
        graph[a].append(b)
        graph[b].append(a)

    levels = defaultdict(list)

    visited = {root}

    queue = deque(
        [(root, 0)]
    )

    while queue:

        node, depth = queue.popleft()

        levels[depth].append(node)

        for neighbour in sorted(
            graph[node]
        ):

            if neighbour in visited:
                continue

            visited.add(neighbour)

            queue.append(
                (
                    neighbour,
                    depth + 1,
                )
            )

    # Any isolated nodes, if something went wrong
    for node in range(number_of_pieces):
        if node not in visited:
            levels[max(levels) + 1].append(
                node
            )

    positions = {}

    for depth, nodes in levels.items():

        count = len(nodes)

        xs = np.linspace(
            -1.0,
            1.0,
            count,
        )

        for x, node in zip(
            xs,
            nodes,
        ):
            positions[node] = (
                float(x),
                float(-depth),
            )

    return positions


# ============================================================
# STEP 6 — SAVE VISUAL OUTPUT
# ============================================================

def save_visual(
    piece_paths,
    selected,
    anchor_id,
    output_path,
):

    edges = [
        (
            item["piece_i"],
            item["piece_j"],
        )
        for item in selected
    ]

    positions = tree_positions(
        number_of_pieces=12,
        edges=edges,
        root=anchor_id,
    )

    fig, ax = plt.subplots(
        figsize=(14, 10)
    )

    for a, b in edges:

        xa, ya = positions[a]
        xb, yb = positions[b]

        ax.plot(
            [xa, xb],
            [ya, yb],
            linewidth=2,
            zorder=1,
        )

    for piece_id, piece_path in enumerate(
        piece_paths
    ):

        x, y = positions[piece_id]

        with Image.open(piece_path) as img:
            image = np.asarray(
                img.convert("RGBA")
            )

        thumbnail = OffsetImage(
            image,
            zoom=0.28,
        )

        box = AnnotationBbox(
            thumbnail,
            (x, y),
            frameon=True,
            pad=0.15,
            zorder=3,
        )

        ax.add_artist(box)

        label = (
            f"{piece_id}"
            + (
                "  [ANCHOR]"
                if piece_id == anchor_id
                else ""
            )
        )

        ax.text(
            x,
            y + 0.30,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title(
        "Frozen CNN + PPO predicted puzzle backbone",
        fontsize=15,
    )

    ax.axis("off")

    ax.margins(0.15)

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the complete Stage-7 frozen "
            "puzzle system on one unseen image."
        )
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to a new JPG/PNG image.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=910001,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--run-name",
        default=None,
    )

    args = parser.parse_args()

    image_path = args.image.expanduser().resolve()

    if not image_path.exists():
        raise FileNotFoundError(
            image_path
        )

    if not SPATIAL_CHECKPOINT.exists():
        raise FileNotFoundError(
            SPATIAL_CHECKPOINT
        )

    ppo_model = find_ppo_model()

    run_name = (
        args.run_name
        if args.run_name
        else image_path.stem
    )

    run_root = (
        STAGE7_ROOT
        / "data"
        / "single_image_runs"
        / run_name
    )

    puzzle_dir = (
        run_root
        / "puzzle_00000"
    )

    run_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 80)
    print("STAGE-7 SINGLE IMAGE END-TO-END TEST")
    print("=" * 80)

    print("Input:")
    print(image_path)

    print()
    print("Spatial model:")
    print(SPATIAL_CHECKPOINT)

    print()
    print("PPO model:")
    print(ppo_model)

    # --------------------------------------------------------
    print()
    print("[1/6] GENERATING 12 IRREGULAR PIECES")
    # --------------------------------------------------------

    metadata = generate_puzzle(
        image_path=image_path,
        output_dir=puzzle_dir,
        seed=args.seed,
    )

    # --------------------------------------------------------
    print()
    print("[2/6] LOADING PIECES")
    # --------------------------------------------------------

    (
        piece_paths,
        pieces,
        valid_mask,
    ) = load_piece_tensors(
        puzzle_dir
    )

    print(
        "  Piece tensor:",
        tuple(pieces.shape),
    )

    # --------------------------------------------------------
    print()
    print("[3/6] FROZEN SPATIAL CNN")
    # --------------------------------------------------------

    candidates = extract_candidates(
        pieces=pieces,
        valid_mask=valid_mask,
        device=args.device,
    )

    print("  Top-5 candidate edges:")

    for candidate in candidates[:5]:

        print(
            "   ",
            f"{candidate['piece_i']}-"
            f"{candidate['piece_j']}",
            f"p={float(candidate['probability']):.4f}",
            f"rank={candidate['rank']}",
        )

    # --------------------------------------------------------
    print()
    print("[4/6] CORNER DETECTION")
    # --------------------------------------------------------

    anchor, corner_predictions = (
        detect_anchor(
            piece_paths
        )
    )

    anchor_id = int(
        anchor["piece_id"]
    )

    print(
        f"  Anchor piece: {anchor_id}"
    )

    print(
        f"  Corner score: "
        f"{anchor['score']:.4f}"
    )

    print(
        f"  Corner type: "
        f"{anchor['corner_type']}"
    )

    # --------------------------------------------------------
    print()
    print("[5/6] FROZEN MASKABLE PPO")
    # --------------------------------------------------------

    selected, env = run_ppo(
        candidates=candidates,
        anchor_piece_id=anchor_id,
        model_path=ppo_model,
        device=args.device,
    )

    # --------------------------------------------------------
    print()
    print("[6/6] EVALUATION + VISUAL")
    # --------------------------------------------------------

    # Ground truth is first used HERE,
    # after all PPO decisions are finished.
    evaluation = evaluate_predictions(
        selected=selected,
        metadata=metadata,
    )

    predicted_visual = (
        run_root
        / "predicted_backbone.png"
    )

    save_visual(
        piece_paths=piece_paths,
        selected=selected,
        anchor_id=anchor_id,
        output_path=predicted_visual,
    )

    summary = {
        "input_image": str(
            image_path
        ),
        "spatial_checkpoint": str(
            SPATIAL_CHECKPOINT
        ),
        "ppo_model": str(
            ppo_model
        ),
        "anchor": anchor,
        "selected_edges": selected,
        "evaluation": evaluation,
        "note": (
            "Ground truth was used only after "
            "PPO inference for evaluation."
        ),
    }

    summary_path = (
        run_root
        / "result.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("RESULT")
    print("=" * 80)

    print(
        f"Selected edges: "
        f"{len(selected)}"
    )

    print(
        f"Correct edges: "
        f"{evaluation['tp']}"
    )

    print(
        f"Wrong edges: "
        f"{evaluation['fp']}"
    )

    print(
        f"Backbone accuracy: "
        f"{evaluation['backbone_accuracy'] * 100:.1f}%"
    )

    print(
        f"Full adjacency F1: "
        f"{evaluation['f1']:.4f}"
    )

    print()
    print(
        "Predicted visual:"
    )
    print(predicted_visual)

    print()
    print(
        "Detailed JSON:"
    )
    print(summary_path)

    print()
    print(
        "IMPORTANT: this Stage-7 model predicts "
        "an adjacency backbone, not exact x/y "
        "piece placement."
    )


if __name__ == "__main__":
    main()
