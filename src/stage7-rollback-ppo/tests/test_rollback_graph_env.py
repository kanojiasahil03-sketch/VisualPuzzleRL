import sys
from pathlib import Path

import numpy as np

STAGE7_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = STAGE7_ROOT / "rl"

if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from rollback_graph_env import RollbackGraphEnv

CANDIDATES = [
    {
        "piece_i": 0,
        "piece_j": 1,
        "probability": 0.90,
        "rank": 1,
    },
    {
        "piece_i": 1,
        "piece_j": 2,
        "probability": 0.80,
        "rank": 2,
    },
    {
        "piece_i": 0,
        "piece_j": 2,
        "probability": 0.70,
        "rank": 3,
    },
]


def make_env(
    true_edges=None,
    max_steps=20,
    min_candidates_before_stop=2,
):
    if true_edges is None:
        true_edges = {
            (0, 1),
            (1, 2),
        }

    return RollbackGraphEnv(
        candidates=CANDIDATES,
        true_edges=true_edges,
        number_of_pieces=3,
        max_steps=max_steps,
        min_candidates_before_stop=(
            min_candidates_before_stop
        ),
    )


def test_reset_returns_valid_observation():
    env = make_env()

    observation, info = env.reset()

    assert observation.shape == (14,)
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)
    assert info["accepted_edge_count"] == 0
    assert info["candidate_index"] == 0


def test_ground_truth_is_not_in_observation():
    first_env = make_env(true_edges={(0, 1)})

    second_env = make_env(true_edges={(0, 2)})

    first_observation, _ = first_env.reset()
    second_observation, _ = second_env.reset()

    np.testing.assert_allclose(
        first_observation,
        second_observation,
    )


def test_connect_adds_edge_and_advances():
    env = make_env()
    env.reset()

    _, reward, terminated, truncated, info = env.step(env.CONNECT)

    assert (0, 1) in info["accepted_edges"]
    assert info["candidate_index"] == 1
    assert reward > 0.0
    assert terminated is False
    assert truncated is False


def test_skip_does_not_add_edge():
    env = make_env()
    env.reset()

    _, _, _, _, info = env.step(env.SKIP)

    assert info["accepted_edge_count"] == 0
    assert info["candidate_index"] == 1


def test_undo_removes_latest_edge_without_advancing():
    env = make_env(true_edges={(1, 2)})

    env.reset()

    # First candidate (0, 1) is false in this test.
    env.step(env.CONNECT)

    _, reward, _, _, info = env.step(env.UNDO_LAST)

    assert info["accepted_edge_count"] == 0
    assert info["candidate_index"] == 1
    assert reward > 0.0


def test_stop_terminates_after_minimum_progress():
    env = make_env()
    env.reset()

    env.step(env.SKIP)
    env.step(env.SKIP)

    assert env.action_masks()[env.STOP]

    _, _, terminated, truncated, info = env.step(
        env.STOP
    )

    assert terminated is True
    assert truncated is False
    assert info["candidate_index"] == 2


def test_action_mask_disables_empty_undo():
    env = make_env()
    env.reset()

    initial_mask = env.action_masks()

    assert initial_mask.tolist() == [
        True,
        True,
        False,
        False,
    ]

    env.step(env.CONNECT)

    updated_mask = env.action_masks()

    assert updated_mask.tolist() == [
        True,
        True,
        True,
        False,
    ]

    env.step(env.SKIP)

    progressed_mask = env.action_masks()

    assert progressed_mask.tolist() == [
        True,
        True,
        True,
        True,
    ]



def test_early_stop_is_rejected_without_terminating():
    env = make_env()
    env.reset()

    observation, reward, terminated, truncated, info = (
        env.step(env.STOP)
    )

    assert observation.shape == (14,)
    assert reward < 0.0
    assert terminated is False
    assert truncated is False
    assert info["candidate_index"] == 0
    assert info["steps_taken"] == 1
    assert info["stop_allowed"] is False

def test_episode_terminates_after_final_candidate():
    env = make_env()
    env.reset()

    env.step(env.SKIP)
    env.step(env.SKIP)

    _, _, terminated, truncated, info = env.step(env.SKIP)

    assert terminated is True
    assert truncated is False
    assert info["candidate_index"] == 3


def test_undo_observation_contains_last_edge_information():
    env = make_env()

    observation, _ = env.reset()

    # No accepted edge exists yet.
    assert observation[9] == 0.0
    assert observation[10] == 0.0
    assert observation[11] == 0.0
    assert observation[12] == 0.0
    assert observation[13] == 0.0

    observation, reward, _, _, _ = env.step(
        env.CONNECT
    )

    # Candidate 1 = edge (0,1), probability 0.90.
    assert reward == 1.0
    assert observation[9] == 1.0

    np.testing.assert_allclose(
        observation[10],
        0.90,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        observation[11],
        1.0 / 3.0,
        atol=1e-6,
    )

    # Before connecting the first edge, the nodes were in
    # separate components.
    assert observation[12] == 0.0

    # No UNDO has been used yet.
    assert observation[13] == 0.0

    observation, reward, _, _, _ = env.step(
        env.UNDO_LAST
    )

    # Undoing a correct edge reduces TP by one.
    assert reward == -1.0

    assert observation[9] == 0.0
    assert observation[10] == 0.0
    assert observation[11] == 0.0
    assert observation[12] == 0.0

    np.testing.assert_allclose(
        observation[13],
        1.0 / 3.0,
        atol=1e-6,
    )


def test_utility_delta_reward():
    # --------------------------------------------------
    # Episode 1:
    # CONNECT true = +1
    # SKIP = 0
    # --------------------------------------------------
    env = make_env(
        true_edges={
            (0, 1),
            (1, 2),
        }
    )

    env.reset()

    # First candidate (0,1) is true.
    _, reward, _, _, _ = env.step(
        env.CONNECT
    )

    assert reward == 1.0

    # Second candidate (1,2) is also true,
    # but SKIP deliberately leaves utility unchanged.
    _, reward, _, _, _ = env.step(
        env.SKIP
    )

    assert reward == 0.0

    # --------------------------------------------------
    # Episode 2:
    # CONNECT false = -1
    # UNDO false = +1
    # --------------------------------------------------
    env = make_env(
        true_edges={
            (1, 2),
        }
    )

    env.reset()

    # First candidate (0,1) is false.
    _, reward, terminated, _, _ = env.step(
        env.CONNECT
    )

    assert reward == -1.0
    assert terminated is False

    # Undo before reaching the end of the candidate list.
    _, reward, terminated, _, _ = env.step(
        env.UNDO_LAST
    )

    assert reward == 1.0
    assert terminated is False

