from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

STAGE7_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"

for path in (TRAINING_DIR, PERCEPTION_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from puzzle_dataset import PuzzleDataset
from piece_context_spatial_encoder import FullSpatialContextModel

DATA_ROOT = STAGE7_ROOT / "data" / "coco_puzzles"

DEFAULT_CHECKPOINT_PATH = STAGE7_ROOT / "models" / "spatial_context_model_best.pt"


def make_pair_mask(
    valid_piece_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Select every valid unordered pair exactly once.

    Shape:
        valid_piece_mask: (B, N)
        returned mask:    (B, N, N)
    """
    batch_size, num_pieces = valid_piece_mask.shape

    upper_triangle = torch.triu(
        torch.ones(
            num_pieces,
            num_pieces,
            dtype=torch.bool,
            device=valid_piece_mask.device,
        ),
        diagonal=1,
    )

    valid_pairs = valid_piece_mask.unsqueeze(2) & valid_piece_mask.unsqueeze(1)

    return valid_pairs & upper_triangle.unsqueeze(0).expand(
        batch_size,
        -1,
        -1,
    )


def calculate_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float | int]:
    predictions = predictions.bool()
    targets = targets.bool()

    true_positive = int((predictions & targets).sum().item())

    false_positive = int((predictions & ~targets).sum().item())

    false_negative = int((~predictions & targets).sum().item())

    true_negative = int((~predictions & ~targets).sum().item())

    precision = true_positive / max(
        true_positive + false_positive,
        1,
    )

    recall = true_positive / max(
        true_positive + false_negative,
        1,
    )

    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    accuracy = (true_positive + true_negative) / max(
        true_positive + false_positive + false_negative + true_negative,
        1,
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
    }


def print_metrics(
    name: str,
    result: dict[str, float | int],
) -> None:
    print(
        f"{name:<24} "
        f"accuracy={result['accuracy']:.4f}  "
        f"precision={result['precision']:.4f}  "
        f"recall={result['recall']:.4f}  "
        f"f1={result['f1']:.4f}"
    )


def collect_predictions(
    model: FullSpatialContextModel,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_probabilities: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    model.eval()

    with torch.no_grad():
        for batch in loader:
            pieces = batch["pieces"].to(
                device,
                non_blocking=True,
            )

            valid_piece_mask = batch["valid_piece_mask"].to(
                device,
                non_blocking=True,
            )

            targets = batch["adjacency"].to(
                device,
                non_blocking=True,
            )

            output = model(
                pieces,
                valid_piece_mask=valid_piece_mask,
            )

            pair_mask = make_pair_mask(valid_piece_mask)

            probabilities = torch.sigmoid(output.adjacency_logits[pair_mask])

            selected_targets = targets[pair_mask]

            all_probabilities.append(probabilities.cpu())

            all_targets.append(selected_targets.cpu())

    return (
        torch.cat(all_probabilities),
        torch.cat(all_targets).bool(),
    )


def run_threshold_sweep(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[float, dict[str, float | int]]:
    thresholds = [
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
    ]

    print()
    print("Validation threshold sweep")
    print("-" * 76)

    best_threshold = thresholds[0]
    best_result: dict[str, float | int] | None = None

    for threshold in thresholds:
        predictions = probabilities >= threshold

        result = calculate_metrics(
            predictions,
            targets,
        )

        print_metrics(
            f"Threshold {threshold:.2f}",
            result,
        )

        if best_result is None or result["f1"] > best_result["f1"]:
            best_threshold = threshold
            best_result = result

    assert best_result is not None

    print()
    print(f"Best validation threshold: " f"{best_threshold:.2f}")

    print(f"Best validation F1: " f"{best_result['f1']:.4f}")

    return best_threshold, best_result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Evaluate the Stage 7 spatial-context adjacency model.")
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help=(
            "Use validation for threshold selection. "
            "Use test only with a fixed threshold."
        ),
    )

    parser.add_argument(
        "--fixed-threshold",
        type=float,
        default=None,
        help=(
            "Fixed threshold for test evaluation. " "Example: --fixed-threshold 0.45"
        ),
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    if args.split == "test" and args.fixed_threshold is None:
        raise ValueError(
            "Test evaluation requires a threshold selected "
            "on validation. Use, for example: "
            "--split test --fixed-threshold 0.45"
        )

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PuzzleDataset(
        DATA_ROOT / args.split,
        image_size=128,
        shuffle_piece_order=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    checkpoint = torch.load(
        args.checkpoint,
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

    probabilities, targets = collect_predictions(
        model=model,
        loader=loader,
        device=device,
    )

    positive_rate = float(targets.float().mean().item())

    heading = f"{args.split.upper()} " "SPATIAL ADJACENCY EVALUATION"

    print("=" * 76)
    print(heading)
    print("=" * 76)
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Puzzles: {len(dataset)}")
    print(f"Pairs: {targets.numel()}")
    print(f"Positive adjacency rate: " f"{positive_rate:.4f}")
    print()

    all_negative = torch.zeros_like(targets)
    all_positive = torch.ones_like(targets)

    print_metrics(
        "All-negative baseline",
        calculate_metrics(
            all_negative,
            targets,
        ),
    )

    print_metrics(
        "All-positive baseline",
        calculate_metrics(
            all_positive,
            targets,
        ),
    )

    if args.split == "validation":
        if args.fixed_threshold is None:
            run_threshold_sweep(
                probabilities,
                targets,
            )
        else:
            threshold = args.fixed_threshold

            result = calculate_metrics(
                probabilities >= threshold,
                targets,
            )

            print()
            print_metrics(
                f"Fixed threshold {threshold:.2f}",
                result,
            )

    else:
        threshold = args.fixed_threshold
        assert threshold is not None

        result = calculate_metrics(
            probabilities >= threshold,
            targets,
        )

        print()
        print("Fixed validation-selected test threshold")
        print("-" * 76)

        print_metrics(
            f"Threshold {threshold:.2f}",
            result,
        )


if __name__ == "__main__":
    main()
