import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

STAGE7_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"

for path in (TRAINING_DIR, PERCEPTION_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from puzzle_dataset import PuzzleDataset
from piece_context_encoder import FullContextModel


def test_forward_loss_backward():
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

    pieces = batch["pieces"]
    targets = batch["adjacency"]
    valid_mask = batch["valid_piece_mask"]

    model = FullContextModel(
        input_channels=4,
        embedding_dim=256,
    )

    output = model(
        pieces,
        valid_piece_mask=valid_mask,
    )

    logits = output.adjacency_logits

    num_pieces = logits.shape[1]

    upper_triangle = torch.triu(
        torch.ones(
            num_pieces,
            num_pieces,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    pair_mask = (
        valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & upper_triangle.unsqueeze(0)
    )

    selected_logits = logits[pair_mask]
    selected_targets = targets[pair_mask]

    positive_count = selected_targets.sum()
    negative_count = selected_targets.numel() - positive_count

    pos_weight = negative_count / positive_count.clamp_min(1.0)

    loss = F.binary_cross_entropy_with_logits(
        selected_logits,
        selected_targets,
        pos_weight=pos_weight,
    )

    assert torch.isfinite(loss)

    loss.backward()

    gradients_found = False

    for parameter in model.parameters():
        if parameter.grad is not None:
            if torch.isfinite(parameter.grad).all():
                gradients_found = True
                break

    assert gradients_found
