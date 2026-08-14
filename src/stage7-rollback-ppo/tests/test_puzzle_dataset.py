import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

STAGE7_ROOT = Path(__file__).resolve().parents[1]

TRAINING_DIR = STAGE7_ROOT / "training"

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from puzzle_dataset import PuzzleDataset


def test_dataset_item_shapes():
    dataset = PuzzleDataset(
        STAGE7_ROOT / "data" / "coco_puzzles" / "train",
        image_size=128,
        shuffle_piece_order=True,
    )

    item = dataset[0]

    assert item["pieces"].shape == (12, 4, 128, 128)
    assert item["adjacency"].shape == (12, 12)
    assert item["valid_piece_mask"].shape == (12,)

    assert torch.allclose(
        item["adjacency"],
        item["adjacency"].T,
    )

    assert torch.all(torch.diag(item["adjacency"]) == 0)


def test_dataloader_batch():
    dataset = PuzzleDataset(
        STAGE7_ROOT / "data" / "coco_puzzles" / "train",
        image_size=128,
        shuffle_piece_order=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    batch = next(iter(loader))

    assert batch["pieces"].shape == (2, 12, 4, 128, 128)
    assert batch["adjacency"].shape == (2, 12, 12)
    assert batch["valid_piece_mask"].shape == (2, 12)
