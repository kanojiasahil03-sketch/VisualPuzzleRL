import sys
from pathlib import Path

import pytest
import torch


STAGE7_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_DIR = STAGE7_ROOT / "perception"

if str(PERCEPTION_DIR) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_DIR))

from piece_context_spatial_encoder import (
    FullSpatialContextModel,
)
from spatial_candidate_edge_extractor import (
    SpatialCandidateEdgeExtractor,
)


def create_checkpoint(
    checkpoint_path: Path,
) -> Path:
    torch.manual_seed(42)

    model = FullSpatialContextModel(
        input_channels=4,
        embedding_dim=256,
        spatial_projection_dim=32,
        spatial_interaction_dim=128,
    )

    torch.save(
        {
            "model_state_dict": (
                model.state_dict()
            ),
            "input_channels": 4,
            "embedding_dim": 256,
            "spatial_projection_dim": 32,
            "spatial_interaction_dim": 128,
        },
        checkpoint_path,
    )

    return checkpoint_path


@pytest.fixture
def extractor(
    tmp_path: Path,
) -> SpatialCandidateEdgeExtractor:
    checkpoint_path = create_checkpoint(
        tmp_path / "spatial_test_model.pt"
    )

    return SpatialCandidateEdgeExtractor(
        checkpoint_path=checkpoint_path,
        top_k=5,
        device="cpu",
    )


@pytest.fixture
def pieces() -> torch.Tensor:
    torch.manual_seed(123)

    return torch.rand(
        4,
        4,
        128,
        128,
    )


def test_returns_exact_top_k(
    extractor,
    pieces,
):
    candidates = extractor.extract(pieces)

    assert len(candidates) == 5


def test_candidates_are_valid_unique_pairs(
    extractor,
    pieces,
):
    candidates = extractor.extract(pieces)

    pairs = [
        (candidate.piece_i, candidate.piece_j)
        for candidate in candidates
    ]

    assert len(pairs) == len(set(pairs))

    for piece_i, piece_j in pairs:
        assert 0 <= piece_i < 4
        assert 0 <= piece_j < 4
        assert piece_i < piece_j


def test_candidates_are_sorted(
    extractor,
    pieces,
):
    candidates = extractor.extract(pieces)

    probabilities = [
        candidate.probability
        for candidate in candidates
    ]

    assert probabilities == sorted(
        probabilities,
        reverse=True,
    )

    assert [
        candidate.rank
        for candidate in candidates
    ] == [1, 2, 3, 4, 5]


def test_extraction_is_deterministic(
    extractor,
    pieces,
):
    first = extractor.extract(pieces)
    second = extractor.extract(pieces)

    assert first == second


def test_model_is_frozen_and_in_eval_mode(
    extractor,
):
    assert not extractor.model.training

    assert all(
        not parameter.requires_grad
        for parameter
        in extractor.model.parameters()
    )


def test_rejects_impossible_top_k(
    tmp_path,
    pieces,
):
    checkpoint_path = create_checkpoint(
        tmp_path / "spatial_test_model.pt"
    )

    extractor = SpatialCandidateEdgeExtractor(
        checkpoint_path=checkpoint_path,
        top_k=7,
        device="cpu",
    )

    # Four pieces have only six unique pairs.
    with pytest.raises(
        ValueError,
        match="exceeds",
    ):
        extractor.extract(pieces)
