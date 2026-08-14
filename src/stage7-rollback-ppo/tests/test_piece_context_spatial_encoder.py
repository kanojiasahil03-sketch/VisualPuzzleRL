import sys
from pathlib import Path

import torch


STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

if str(PERCEPTION_DIR) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_DIR))

from piece_context_spatial_encoder import (
    FullSpatialContextModel,
)


def make_model() -> FullSpatialContextModel:
    return FullSpatialContextModel(
        input_channels=4,
        embedding_dim=256,
        spatial_projection_dim=32,
        spatial_interaction_dim=128,
    )


def test_spatial_model_output_shapes():
    model = make_model()
    model.eval()

    pieces = torch.rand(
        1,
        4,
        4,
        128,
        128,
    )

    valid_mask = torch.ones(
        1,
        4,
        dtype=torch.bool,
    )

    with torch.no_grad():
        output = model(
            pieces,
            valid_piece_mask=valid_mask,
        )

    assert output.piece_embeddings.shape == (
        1,
        4,
        256,
    )

    assert (
        output.contextual_embeddings.shape
        == (1, 4, 256)
    )

    assert output.global_reference.shape == (
        1,
        256,
    )

    assert output.adjacency_logits.shape == (
        1,
        4,
        4,
    )


def test_spatial_model_is_symmetric():
    model = make_model()
    model.eval()

    pieces = torch.rand(
        1,
        4,
        4,
        128,
        128,
    )

    valid_mask = torch.ones(
        1,
        4,
        dtype=torch.bool,
    )

    with torch.no_grad():
        logits = model(
            pieces,
            valid_piece_mask=valid_mask,
        ).adjacency_logits

    torch.testing.assert_close(
        logits,
        logits.transpose(1, 2),
        rtol=1e-5,
        atol=1e-5,
    )


def test_spatial_model_permutation_equivariance():
    model = make_model()
    model.eval()

    pieces = torch.rand(
        1,
        4,
        4,
        128,
        128,
    )

    valid_mask = torch.ones(
        1,
        4,
        dtype=torch.bool,
    )

    permutation = torch.tensor(
        [2, 0, 3, 1]
    )

    with torch.no_grad():
        original_logits = model(
            pieces,
            valid_piece_mask=valid_mask,
        ).adjacency_logits

        permuted_logits = model(
            pieces[:, permutation],
            valid_piece_mask=(
                valid_mask[:, permutation]
            ),
        ).adjacency_logits

    expected_permuted_logits = (
        original_logits[
            :, permutation
        ][
            :, :, permutation
        ]
    )

    torch.testing.assert_close(
        permuted_logits,
        expected_permuted_logits,
        rtol=1e-4,
        atol=1e-4,
    )


def test_spatial_branch_receives_gradients():
    model = make_model()
    model.train()

    pieces = torch.rand(
        1,
        4,
        4,
        128,
        128,
    )

    valid_mask = torch.ones(
        1,
        4,
        dtype=torch.bool,
    )

    targets = torch.randint(
        low=0,
        high=2,
        size=(1, 4, 4),
    ).float()

    output = model(
        pieces,
        valid_piece_mask=valid_mask,
    )

    upper_triangle = torch.triu(
        torch.ones(
            4,
            4,
            dtype=torch.bool,
        ),
        diagonal=1,
    ).unsqueeze(0)

    selected_logits = (
        output.adjacency_logits[
            upper_triangle
        ]
    )

    selected_targets = targets[
        upper_triangle
    ]

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        selected_logits,
        selected_targets,
    )

    loss.backward()

    projection_weight = (
        model
        .spatial_interaction
        .local_projection[0]
        .weight
    )

    assert projection_weight.grad is not None

    assert torch.isfinite(
        projection_weight.grad
    ).all()

    assert (
        projection_weight.grad.abs().sum()
        > 0
    )
