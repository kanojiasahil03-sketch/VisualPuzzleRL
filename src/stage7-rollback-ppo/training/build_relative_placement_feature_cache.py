from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

STAGE7_ROOT = Path(__file__).resolve().parents[1]

PERCEPTION_DIR = STAGE7_ROOT / "perception"
TRAINING_DIR = STAGE7_ROOT / "training"

sys.path.insert(0, str(PERCEPTION_DIR))
sys.path.insert(0, str(TRAINING_DIR))

from piece_context_spatial_encoder import FullSpatialContextModel
from puzzle_dataset import PuzzleDataset

DATA_ROOT = STAGE7_ROOT / "data" / "coco_puzzles"

LABEL_ROOT = STAGE7_ROOT / "data" / "relative_placement_labels"

OUTPUT_ROOT = STAGE7_ROOT / "data" / "relative_placement_feature_cache"

CHECKPOINT_PATH = STAGE7_ROOT / "models" / "spatial_context_model_selected.pt"


def load_labels(split):
    path = LABEL_ROOT / f"{split}.json"

    data = json.loads(path.read_text())

    grouped = defaultdict(list)

    for sample in data["samples"]:
        grouped[sample["puzzle_name"]].append(sample)

    return grouped


def load_frozen_model(device):
    checkpoint = torch.load(
        CHECKPOINT_PATH,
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


@torch.inference_mode()
def build_split(
    split,
    model,
    device,
):
    print()
    print("=" * 70)
    print(f"BUILDING {split.upper()} PLACEMENT FEATURE CACHE")
    print("=" * 70)

    dataset = PuzzleDataset(
        DATA_ROOT / split,
        image_size=128,
        shuffle_piece_order=False,
    )

    labels = load_labels(split)

    records = []

    total_pairs = 0

    for index in range(len(dataset)):
        item = dataset[index]

        puzzle_name = item["puzzle_name"]

        if puzzle_name not in labels:
            continue

        puzzle_dir = dataset.puzzle_dirs[index]

        metadata = json.loads((puzzle_dir / "metadata.json").read_text())

        pieces_metadata = sorted(
            metadata["pieces"],
            key=lambda p: int(p["piece_id"]),
        )

        sizes = []

        for piece in pieces_metadata:
            x1, y1, x2, y2 = piece["bbox"]

            sizes.append(
                [
                    x2 - x1,
                    y2 - y1,
                ]
            )

        sizes = torch.tensor(
            sizes,
            dtype=torch.float32,
        )

        pieces = item["pieces"].to(
            device,
            dtype=torch.float32,
        )

        valid_mask = item["valid_piece_mask"].to(
            device,
            dtype=torch.bool,
        )

        (
            spatial_features,
            piece_embeddings,
        ) = model.encode_puzzles(pieces.unsqueeze(0))

        (
            contextual_embeddings,
            global_reference,
        ) = model.context_model(
            piece_embeddings,
            valid_piece_mask=(valid_mask.unsqueeze(0)),
        )

        puzzle_samples = labels[puzzle_name]

        pair_i = torch.tensor(
            [int(sample["piece_i"]) for sample in puzzle_samples],
            dtype=torch.long,
        )

        pair_j = torch.tensor(
            [int(sample["piece_j"]) for sample in puzzle_samples],
            dtype=torch.long,
        )

        targets = torch.tensor(
            [
                [
                    float(sample["target_dx"]),
                    float(sample["target_dy"]),
                ]
                for sample in puzzle_samples
            ],
            dtype=torch.float32,
        )

        records.append(
            {
                "puzzle_name": puzzle_name,
                # Frozen observable features only.
                "spatial": spatial_features[0].cpu().half(),
                "contextual": contextual_embeddings[0].cpu(),
                "global_reference": global_reference[0].cpu(),
                # Observable piece PNG sizes.
                "sizes": sizes,
                # Training pair identities.
                "pair_i": pair_i,
                "pair_j": pair_j,
                # GT supervision only.
                "targets": targets,
            }
        )

        total_pairs += len(puzzle_samples)

        if (index + 1) % 50 == 0 or index + 1 == len(dataset):
            print(f"  {index + 1}/" f"{len(dataset)} puzzles")

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_ROOT / f"{split}.pt"

    torch.save(
        {
            "schema_version": 1,
            "split": split,
            "frozen_checkpoint": str(CHECKPOINT_PATH),
            "number_of_puzzles": len(records),
            "number_of_pairs": total_pairs,
            "records": records,
        },
        output_path,
    )

    size_mb = output_path.stat().st_size / (1024 * 1024)

    print()
    print(f"Puzzles: {len(records)}")

    print(f"Directional pairs: " f"{total_pairs}")

    print(f"Saved: {output_path}")

    print(f"Cache size: " f"{size_mb:.1f} MB")

    first = records[0]

    print()
    print("FIRST RECORD")

    print(
        "  spatial:",
        tuple(first["spatial"].shape),
    )

    print(
        "  contextual:",
        tuple(first["contextual"].shape),
    )

    print(
        "  global:",
        tuple(first["global_reference"].shape),
    )

    print(
        "  sizes:",
        tuple(first["sizes"].shape),
    )

    print(
        "  pairs:",
        tuple(first["targets"].shape),
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    print(f"Frozen spatial model: " f"{CHECKPOINT_PATH}")

    model = load_frozen_model(device)

    # Keep test completely untouched.
    build_split(
        "train",
        model,
        device,
    )

    build_split(
        "validation",
        model,
        device,
    )

    print()
    print("TEST SPLIT NOT ACCESSED.")


if __name__ == "__main__":
    main()
