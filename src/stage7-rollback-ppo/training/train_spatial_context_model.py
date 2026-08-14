from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

STAGE7_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"

for path in (TRAINING_DIR, PERCEPTION_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from piece_context_spatial_encoder import FullSpatialContextModel
from puzzle_dataset import PuzzleDataset

DATA_ROOT = STAGE7_ROOT / "data" / "coco_puzzles"
MODEL_DIR = STAGE7_ROOT / "models"
RESULTS_DIR = STAGE7_ROOT / "results" / "spatial_context_training"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_pair_mask(
    valid_piece_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Select each unordered valid pair exactly once.

    Only the upper triangle is used:
        i < j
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


def calculate_pos_weight(
    dataset: PuzzleDataset,
) -> float:
    """
    Calculate negative-to-positive pair ratio from the training set.
    """
    positive_pairs = 0
    total_pairs = 0

    for index in range(len(dataset)):
        item = dataset[index]
        adjacency = item["adjacency"]

        num_pieces = adjacency.shape[0]

        upper_triangle = torch.triu(
            torch.ones(
                num_pieces,
                num_pieces,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        selected_targets = adjacency[upper_triangle]

        positive_pairs += int(selected_targets.sum().item())
        total_pairs += int(selected_targets.numel())

    negative_pairs = total_pairs - positive_pairs

    if positive_pairs == 0:
        raise RuntimeError("Training data contains no positive adjacency pairs")

    return negative_pairs / positive_pairs


def calculate_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, int]:
    probabilities = torch.sigmoid(logits)
    predictions = probabilities >= threshold
    true_labels = targets >= 0.5

    true_positive = int(torch.logical_and(predictions, true_labels).sum().item())

    false_positive = int(
        torch.logical_and(
            predictions,
            torch.logical_not(true_labels),
        )
        .sum()
        .item()
    )

    false_negative = int(
        torch.logical_and(
            torch.logical_not(predictions),
            true_labels,
        )
        .sum()
        .item()
    )

    true_negative = int(
        torch.logical_and(
            torch.logical_not(predictions),
            torch.logical_not(true_labels),
        )
        .sum()
        .item()
    )

    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
    }


def finalise_metrics(
    counts: dict[str, int],
) -> dict[str, float]:
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    tn = counts["tn"]

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def run_epoch(
    model: FullSpatialContextModel,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor,
    optimizer: AdamW | None,
) -> dict[str, float]:
    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_pairs = 0

    metric_counts = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 0,
    }

    for batch in loader:
        pieces = batch["pieces"].to(
            device,
            non_blocking=True,
        )

        targets = batch["adjacency"].to(
            device,
            non_blocking=True,
        )

        valid_piece_mask = batch["valid_piece_mask"].to(
            device,
            non_blocking=True,
        )

        pair_mask = make_pair_mask(valid_piece_mask)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            output = model(
                pieces,
                valid_piece_mask=valid_piece_mask,
            )

            selected_logits = output.adjacency_logits[pair_mask]
            selected_targets = targets[pair_mask]

            loss = F.binary_cross_entropy_with_logits(
                selected_logits,
                selected_targets,
                pos_weight=pos_weight,
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        pair_count = int(selected_targets.numel())

        total_loss += float(loss.item()) * pair_count
        total_pairs += pair_count

        batch_counts = calculate_metrics(
            selected_logits.detach(),
            selected_targets.detach(),
        )

        for key in metric_counts:
            metric_counts[key] += batch_counts[key]

    metrics = finalise_metrics(metric_counts)
    metrics["loss"] = total_loss / max(total_pairs, 1)

    return metrics


def save_checkpoint(
    model: FullSpatialContextModel,
    optimizer: AdamW,
    epoch: int,
    validation_metrics: dict[str, float],
    path: Path,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation_metrics": validation_metrics,
        "input_channels": 4,
        "embedding_dim": 256,
        "image_size": 128,
    }

    torch.save(checkpoint, path)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pos-weight-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to the calculated positive-class weight.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("STAGE 7 SPATIAL CONTEXT MODEL TRAINING")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")

    train_dataset = PuzzleDataset(
        DATA_ROOT / "train",
        image_size=128,
        shuffle_piece_order=True,
    )

    validation_dataset = PuzzleDataset(
        DATA_ROOT / "validation",
        image_size=128,
        shuffle_piece_order=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"Training puzzles: {len(train_dataset)}")
    print(f"Validation puzzles: {len(validation_dataset)}")

    base_pos_weight = calculate_pos_weight(train_dataset)

    pos_weight_value = base_pos_weight * args.pos_weight_scale

    print(f"Base positive-class weight: " f"{base_pos_weight:.4f}")

    print(f"Positive-weight scale: " f"{args.pos_weight_scale:.2f}")

    print(f"Effective positive-class weight: " f"{pos_weight_value:.4f}")

    # pos_weight_value = calculate_pos_weight(train_dataset)

    # print(f"Positive-class weight: {pos_weight_value:.4f}")

    pos_weight = torch.tensor(
        pos_weight_value,
        dtype=torch.float32,
        device=device,
    )

    model = FullSpatialContextModel(
        input_channels=4,
        embedding_dim=256,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_checkpoint_path = MODEL_DIR / "spatial_context_model_best.pt"

    last_checkpoint_path = MODEL_DIR / "spatial_context_model_last.pt"

    history_path = RESULTS_DIR / "training_history.json"

    history = []

    best_validation_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            pos_weight=pos_weight,
            optimizer=optimizer,
        )

        validation_metrics = run_epoch(
            model=model,
            loader=validation_loader,
            device=device,
            pos_weight=pos_weight,
            optimizer=None,
        )

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }

        history.append(record)

        print()
        print(f"Epoch {epoch}/{args.epochs}")

        print(
            "Train: "
            f"loss={train_metrics['loss']:.4f}, "
            f"precision={train_metrics['precision']:.4f}, "
            f"recall={train_metrics['recall']:.4f}, "
            f"f1={train_metrics['f1']:.4f}"
        )

        print(
            "Validation: "
            f"loss={validation_metrics['loss']:.4f}, "
            f"precision={validation_metrics['precision']:.4f}, "
            f"recall={validation_metrics['recall']:.4f}, "
            f"f1={validation_metrics['f1']:.4f}"
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            validation_metrics=validation_metrics,
            path=last_checkpoint_path,
        )

        if validation_metrics["f1"] > best_validation_f1:
            best_validation_f1 = validation_metrics["f1"]
            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_metrics=validation_metrics,
                path=best_checkpoint_path,
            )

            print(f"Saved new best checkpoint: " f"{best_checkpoint_path}")

        else:
            epochs_without_improvement += 1

        with open(
            history_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                history,
                file,
                indent=2,
            )

        if epochs_without_improvement >= args.patience:
            print()
            print(
                "Early stopping: validation F1 did not improve "
                f"for {args.patience} epochs."
            )
            break

    print()
    print("=" * 72)
    print("TRAINING COMPLETE")
    print("=" * 72)
    print(f"Best validation F1: {best_validation_f1:.4f}")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
