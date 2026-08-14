from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

STAGE7_ROOT = Path(__file__).resolve().parents[1]

PERCEPTION_DIR = STAGE7_ROOT / "perception"

sys.path.insert(0, str(PERCEPTION_DIR))

from relative_placement_model import RelativePlacementHead

CACHE_ROOT = STAGE7_ROOT / "data" / "relative_placement_feature_cache"

MODEL_DIR = STAGE7_ROOT / "models"

RESULT_DIR = STAGE7_ROOT / "results" / "relative_placement"

TRAIN_CACHE = CACHE_ROOT / "train.pt"
VAL_CACHE = CACHE_ROOT / "validation.pt"

OUTPUT_MODEL = MODEL_DIR / "relative_placement_head_selected.pt"

HISTORY_PATH = RESULT_DIR / "training_history.json"


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------


class PlacementFeatureDataset(Dataset):
    """
    Uses only cached observable frozen features as model input.

    Ground-truth dx/dy appears only as the supervised target.
    """

    def __init__(
        self,
        cache_path: str | Path,
    ):
        cache_path = Path(cache_path)

        if not cache_path.exists():
            raise FileNotFoundError(cache_path)

        cache = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=False,
        )

        self.records = cache["records"]

        self.index = []

        for record_index, record in enumerate(self.records):
            number_of_pairs = int(record["targets"].shape[0])

            for pair_index in range(number_of_pairs):
                self.index.append(
                    (
                        record_index,
                        pair_index,
                    )
                )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        (
            record_index,
            pair_index,
        ) = self.index[index]

        record = self.records[record_index]

        piece_i = int(record["pair_i"][pair_index])

        piece_j = int(record["pair_j"][pair_index])

        size_i = record["sizes"][piece_i].float()

        size_j = record["sizes"][piece_j].float()

        diag_i = torch.linalg.vector_norm(size_i)

        diag_j = torch.linalg.vector_norm(size_j)

        pair_scale = 0.5 * (diag_i + diag_j)

        return {
            "contextual_i": record["contextual"][piece_i].float(),
            "contextual_j": record["contextual"][piece_j].float(),
            "global_reference": record["global_reference"].float(),
            "spatial_i": record["spatial"][piece_i].float(),
            "spatial_j": record["spatial"][piece_j].float(),
            "size_i": size_i,
            "size_j": size_j,
            "target": record["targets"][pair_index].float(),
            "pair_scale": pair_scale.float(),
        }


# ---------------------------------------------------------
# Model forward helper
# ---------------------------------------------------------


def predict_batch(
    model,
    batch,
    device,
):
    return model(
        contextual_i=batch["contextual_i"].to(device),
        contextual_j=batch["contextual_j"].to(device),
        global_reference=batch["global_reference"].to(device),
        spatial_i=batch["spatial_i"].to(device),
        spatial_j=batch["spatial_j"].to(device),
        size_i=batch["size_i"].to(device),
        size_j=batch["size_j"].to(device),
    )


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------


@torch.no_grad()
def evaluate(
    model,
    loader,
    loss_function,
    device,
):
    model.eval()

    total_samples = 0

    total_loss = 0.0

    total_dx_abs = 0.0
    total_dy_abs = 0.0

    total_vector_error = 0.0
    total_pixel_error = 0.0

    for batch in loader:

        target = batch["target"].to(device)

        prediction = predict_batch(
            model,
            batch,
            device,
        )

        loss = loss_function(
            prediction,
            target,
        )

        error = prediction - target

        abs_error = error.abs()

        vector_error = torch.linalg.vector_norm(
            error,
            dim=1,
        )

        pair_scale = batch["pair_scale"].to(device)

        pixel_error = vector_error * pair_scale

        batch_size = target.shape[0]

        total_samples += batch_size

        total_loss += loss.item() * batch_size

        total_dx_abs += abs_error[:, 0].sum().item()

        total_dy_abs += abs_error[:, 1].sum().item()

        total_vector_error += vector_error.sum().item()

        total_pixel_error += pixel_error.sum().item()

    return {
        "loss": total_loss / total_samples,
        "dx_mae": total_dx_abs / total_samples,
        "dy_mae": total_dy_abs / total_samples,
        "mean_normalized_error": total_vector_error / total_samples,
        "mean_pixel_error": total_pixel_error / total_samples,
    }


# ---------------------------------------------------------
# Zero-prediction baseline
# ---------------------------------------------------------


@torch.no_grad()
def zero_baseline(
    loader,
):
    total_samples = 0

    total_dx_abs = 0.0
    total_dy_abs = 0.0

    total_vector_error = 0.0
    total_pixel_error = 0.0

    for batch in loader:

        target = batch["target"]

        error = -target

        abs_error = error.abs()

        vector_error = torch.linalg.vector_norm(
            error,
            dim=1,
        )

        pixel_error = vector_error * batch["pair_scale"]

        batch_size = target.shape[0]

        total_samples += batch_size

        total_dx_abs += abs_error[:, 0].sum().item()

        total_dy_abs += abs_error[:, 1].sum().item()

        total_vector_error += vector_error.sum().item()

        total_pixel_error += pixel_error.sum().item()

    return {
        "dx_mae": total_dx_abs / total_samples,
        "dy_mae": total_dy_abs / total_samples,
        "mean_normalized_error": total_vector_error / total_samples,
        "mean_pixel_error": total_pixel_error / total_samples,
    }


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("RELATIVE PLACEMENT TRAINING")
    print("=" * 72)

    print(f"Device: {device}")

    train_dataset = PlacementFeatureDataset(TRAIN_CACHE)

    validation_dataset = PlacementFeatureDataset(VAL_CACHE)

    print(f"Train samples: " f"{len(train_dataset)}")

    print(f"Validation samples: " f"{len(validation_dataset)}")

    batch_size = 128

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    print()
    print("Validation zero-prediction baseline:")

    baseline = zero_baseline(validation_loader)

    print(f"  dx MAE: " f"{baseline['dx_mae']:.4f}")

    print(f"  dy MAE: " f"{baseline['dy_mae']:.4f}")

    print(f"  normalized error: " f"{baseline['mean_normalized_error']:.4f}")

    print(f"  pixel error: " f"{baseline['mean_pixel_error']:.2f}px")

    model = RelativePlacementHead().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    loss_function = nn.SmoothL1Loss(beta=0.1)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-5,
    )

    maximum_epochs = 80
    early_stop_patience = 12

    best_validation_error = math.inf
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 72)
    print("TRAINING")
    print("=" * 72)

    for epoch in range(1, maximum_epochs + 1):

        model.train()

        total_train_loss = 0.0
        total_train_samples = 0

        for batch in train_loader:

            target = batch["target"].to(device)

            optimizer.zero_grad(set_to_none=True)

            prediction = predict_batch(
                model,
                batch,
                device,
            )

            loss = loss_function(
                prediction,
                target,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            batch_size_actual = target.shape[0]

            total_train_loss += loss.item() * batch_size_actual

            total_train_samples += batch_size_actual

        train_loss = total_train_loss / total_train_samples

        validation = evaluate(
            model,
            validation_loader,
            loss_function,
            device,
        )

        scheduler.step(validation["mean_normalized_error"])

        learning_rate = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "learning_rate": learning_rate,
            **validation,
        }

        history.append(record)

        print(
            f"Epoch {epoch:03d} | "
            f"train {train_loss:.5f} | "
            f"val {validation['loss']:.5f} | "
            f"dx {validation['dx_mae']:.4f} | "
            f"dy {validation['dy_mae']:.4f} | "
            f"norm "
            f"{validation['mean_normalized_error']:.4f} | "
            f"pixel "
            f"{validation['mean_pixel_error']:.2f}px | "
            f"lr {learning_rate:.2e}"
        )

        current_error = validation["mean_normalized_error"]

        if current_error < best_validation_error - 1e-5:

            best_validation_error = current_error

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_metrics": validation,
                    "architecture": "RelativePlacementHead",
                    "embedding_dim": 256,
                    "spatial_channels": 256,
                    "spatial_projection_dim": 32,
                    "spatial_feature_dim": 128,
                    "target_definition": (
                        "ordered top-left crop "
                        "displacement normalized "
                        "by mean pair crop diagonal"
                    ),
                    "ground_truth_usage": (
                        "bbox-derived dx/dy used "
                        "only as supervised "
                        "training target"
                    ),
                    "frozen_perception": str(
                        STAGE7_ROOT / "models" / "spatial_context_model_selected.pt"
                    ),
                    "seed": SEED,
                },
                OUTPUT_MODEL,
            )

            print("  -> NEW BEST MODEL SAVED")

        else:
            epochs_without_improvement += 1

        HISTORY_PATH.write_text(
            json.dumps(
                {
                    "baseline": baseline,
                    "best_epoch": best_epoch,
                    "best_validation_error": best_validation_error,
                    "history": history,
                },
                indent=2,
            )
        )

        if epochs_without_improvement >= early_stop_patience:
            print()
            print("Early stopping.")
            break

    print()
    print("=" * 72)
    print("TRAINING COMPLETE")
    print("=" * 72)

    print(f"Best epoch: {best_epoch}")

    print(f"Best normalized validation error: " f"{best_validation_error:.4f}")

    print(f"Selected model: " f"{OUTPUT_MODEL}")

    print()
    print("TEST SPLIT HAS NOT BEEN ACCESSED.")


if __name__ == "__main__":
    main()
