import sys
from pathlib import Path

import torch


STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

if str(PERCEPTION_DIR) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_DIR))

from piece_context_encoder import FullContextModel


def test_context_model_shapes():
    model = FullContextModel(
        input_channels=4,
        embedding_dim=256,
    )

    pieces = torch.randn(2, 12, 4, 128, 128)
    valid_mask = torch.ones(2, 12, dtype=torch.bool)

    output = model(
        pieces,
        valid_piece_mask=valid_mask,
    )

    assert output.piece_embeddings.shape == (2, 12, 256)
    assert output.contextual_embeddings.shape == (2, 12, 256)
    assert output.global_reference.shape == (2, 256)
    assert output.adjacency_logits.shape == (2, 12, 12)

    assert torch.all(
        output.adjacency_logits[:, range(12), range(12)] < -1e8
    )


def test_pair_predictions_are_symmetric():
    model = FullContextModel(
        input_channels=4,
        embedding_dim=256,
    )

    model.eval()

    pieces = torch.randn(1, 6, 4, 128, 128)

    with torch.no_grad():
        output = model(pieces)

    logits = output.adjacency_logits

    assert torch.allclose(
        logits,
        logits.transpose(1, 2),
        atol=1e-5,
    )


def test_piece_order_does_not_change_pair_scores():
    torch.manual_seed(7)

    model = FullContextModel(
        input_channels=4,
        embedding_dim=256,
    )
    model.eval()

    pieces = torch.randn(1, 5, 4, 128, 128)

    permutation = torch.tensor([3, 0, 4, 1, 2])
    inverse = torch.argsort(permutation)

    with torch.no_grad():
        original = model(pieces).adjacency_logits

        shuffled_pieces = pieces[:, permutation]
        shuffled = model(shuffled_pieces).adjacency_logits

        restored = shuffled[:, inverse][:, :, inverse]

    assert torch.allclose(
        original,
        restored,
        atol=1e-4,
    )
