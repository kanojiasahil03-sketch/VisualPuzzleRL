import sys
from pathlib import Path

import pytest

STAGE7_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"

for path in (TRAINING_DIR, PERCEPTION_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from candidate_edge_extractor import CandidateEdgeExtractor
from puzzle_dataset import PuzzleDataset

CHECKPOINT_PATH = STAGE7_ROOT / "models" / "context_model_selected.pt"

DATASET_PATH = STAGE7_ROOT / "data" / "coco_puzzles" / "validation"


@pytest.fixture(scope="module")
def extractor():
    return CandidateEdgeExtractor(
        checkpoint_path=CHECKPOINT_PATH,
        top_k=50,
        device="cpu",
    )


@pytest.fixture(scope="module")
def puzzle_item():
    dataset = PuzzleDataset(
        DATASET_PATH,
        image_size=128,
        shuffle_piece_order=False,
    )

    return dataset[0]


def test_returns_exactly_top_50(
    extractor,
    puzzle_item,
):
    candidates = extractor.extract(
        pieces=puzzle_item["pieces"],
        valid_piece_mask=puzzle_item["valid_piece_mask"],
    )

    assert len(candidates) == 50


def test_candidate_pairs_are_valid_and_unique(
    extractor,
    puzzle_item,
):
    candidates = extractor.extract(
        pieces=puzzle_item["pieces"],
        valid_piece_mask=puzzle_item["valid_piece_mask"],
    )

    pairs = []

    for candidate in candidates:
        assert candidate.piece_i < candidate.piece_j
        assert 0.0 <= candidate.probability <= 1.0
        assert candidate.rank >= 1

        pairs.append((candidate.piece_i, candidate.piece_j))

    assert len(pairs) == len(set(pairs))


def test_probabilities_are_sorted(
    extractor,
    puzzle_item,
):
    candidates = extractor.extract(
        pieces=puzzle_item["pieces"],
        valid_piece_mask=puzzle_item["valid_piece_mask"],
    )

    probabilities = [candidate.probability for candidate in candidates]

    assert probabilities == sorted(
        probabilities,
        reverse=True,
    )

    assert [candidate.rank for candidate in candidates] == list(range(1, 51))


def test_repeated_inference_is_deterministic(
    extractor,
    puzzle_item,
):
    first_result = extractor.extract(
        pieces=puzzle_item["pieces"],
        valid_piece_mask=puzzle_item["valid_piece_mask"],
    )

    second_result = extractor.extract(
        pieces=puzzle_item["pieces"],
        valid_piece_mask=puzzle_item["valid_piece_mask"],
    )

    assert first_result == second_result


def test_model_is_frozen_and_in_evaluation_mode(
    extractor,
):
    assert extractor.model.training is False

    assert all(
        parameter.requires_grad is False for parameter in extractor.model.parameters()
    )
