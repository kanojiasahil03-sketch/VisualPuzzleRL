import sys
from pathlib import Path

import numpy as np
import torch

STAGE7_ROOT = Path(__file__).resolve().parents[1]

TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"
RL_DIR = STAGE7_ROOT / "rl"

for path in (
    TRAINING_DIR,
    PERCEPTION_DIR,
    RL_DIR,
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from puzzle_dataset import PuzzleDataset
from candidate_edge_extractor import CandidateEdgeExtractor
from rollback_graph_env import RollbackGraphEnv

CHECKPOINT_PATH = STAGE7_ROOT / "models" / "context_model_selected.pt"

VALIDATION_DATASET_PATH = STAGE7_ROOT / "data" / "coco_puzzles" / "validation"


def adjacency_to_edge_set(
    adjacency: torch.Tensor,
    valid_piece_mask: torch.Tensor,
) -> set[tuple[int, int]]:
    """
    Convert the training-label adjacency matrix into an edge set.

    This edge set is supplied only to the environment reward and
    evaluation logic. It is not included in the observation.
    """
    adjacency = adjacency.bool()
    valid_piece_mask = valid_piece_mask.bool()

    number_of_slots = adjacency.shape[0]

    true_edges: set[tuple[int, int]] = set()

    for piece_i in range(number_of_slots):
        if not valid_piece_mask[piece_i]:
            continue

        for piece_j in range(
            piece_i + 1,
            number_of_slots,
        ):
            if not valid_piece_mask[piece_j]:
                continue

            if adjacency[piece_i, piece_j]:
                true_edges.add((piece_i, piece_j))

    return true_edges


def build_real_environment() -> RollbackGraphEnv:
    dataset = PuzzleDataset(
        VALIDATION_DATASET_PATH,
        image_size=128,
        shuffle_piece_order=False,
    )

    puzzle = dataset[0]

    extractor = CandidateEdgeExtractor(
        checkpoint_path=CHECKPOINT_PATH,
        top_k=50,
        device="cpu",
    )

    candidates = extractor.extract(
        pieces=puzzle["pieces"],
        valid_piece_mask=puzzle["valid_piece_mask"],
    )

    true_edges = adjacency_to_edge_set(
        adjacency=puzzle["adjacency"],
        valid_piece_mask=puzzle["valid_piece_mask"],
    )

    number_of_pieces = int(puzzle["valid_piece_mask"].sum().item())

    return RollbackGraphEnv(
        candidates=candidates,
        true_edges=true_edges,
        number_of_pieces=number_of_pieces,
        max_steps=150,
    )


def test_real_puzzle_environment_reset():
    env = build_real_environment()

    observation, info = env.reset()

    assert observation.shape == (10,)
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)

    assert len(env.candidates) == 50
    assert len(env.true_edges) > 0

    assert info["candidate_index"] == 0
    assert info["accepted_edge_count"] == 0


def test_real_candidates_are_sorted():
    env = build_real_environment()

    probabilities = [candidate.probability for candidate in env.candidates]

    assert probabilities == sorted(
        probabilities,
        reverse=True,
    )


def test_greedy_policy_completes_real_episode():
    env = build_real_environment()

    observation, info = env.reset()

    terminated = False
    truncated = False
    total_reward = 0.0

    while not terminated and not truncated:
        candidate = info["candidate"]

        if candidate is None:
            action = env.STOP
        elif candidate["probability"] >= 0.50:
            action = env.CONNECT
        else:
            action = env.SKIP

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        total_reward += reward

    assert terminated is True
    assert truncated is False

    assert info["candidate_index"] == 50
    assert 0.0 <= info["precision"] <= 1.0
    assert 0.0 <= info["recall"] <= 1.0
    assert 0.0 <= info["f1"] <= 1.0

    assert np.isfinite(total_reward)


def test_random_valid_actions_do_not_crash():
    env = build_real_environment()

    observation, info = env.reset()

    terminated = False
    truncated = False
    steps = 0

    rng = np.random.default_rng(42)

    while not terminated and not truncated and steps < 150:
        mask = env.action_masks()
        valid_actions = np.flatnonzero(mask)

        action = int(rng.choice(valid_actions))

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        assert env.observation_space.contains(observation)

        assert np.isfinite(reward)

        steps += 1

    assert terminated or truncated
