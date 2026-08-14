from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "rl"

if str(RL_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(RL_DIR),
    )


from component_growth_env import (
    ComponentGrowthEnv,
)


CANDIDATES = [
    {
        "piece_i": 0,
        "piece_j": 1,
        "probability": 0.95,
        "rank": 1,
    },
    {
        "piece_i": 1,
        "piece_j": 2,
        "probability": 0.90,
        "rank": 2,
    },
    {
        "piece_i": 0,
        "piece_j": 2,
        "probability": 0.80,
        "rank": 3,
    },
    {
        "piece_i": 2,
        "piece_j": 3,
        "probability": 0.70,
        "rank": 4,
    },
    {
        "piece_i": 1,
        "piece_j": 3,
        "probability": 0.60,
        "rank": 5,
    },
]


def make_env(
    true_edges=None,
):
    if true_edges is None:
        true_edges = {
            (0, 1),
            (1, 2),
            (2, 3),
        }

    return ComponentGrowthEnv(
        candidates=CANDIDATES,
        true_edges=true_edges,
        number_of_pieces=4,
        anchor_piece_id=0,
    )


def test_reset_starts_from_anchor_only():
    env = make_env()

    observation, info = env.reset()

    assert env.component_members == {0}
    assert env.accepted_edges == set()

    assert observation.shape == (
        env.observation_size,
    )

    assert info["component_size"] == 1
    assert info["accepted_edges"] == 0


def test_initial_mask_only_exposes_anchor_frontier():
    env = make_env()

    env.reset()

    mask = env.action_masks()

    # Candidate 0 = 0-1
    # Candidate 2 = 0-2
    #
    # These are the only candidates touching anchor 0.
    expected = np.asarray(
        [
            True,
            False,
            True,
            False,
            False,
        ],
        dtype=bool,
    )

    np.testing.assert_array_equal(
        mask,
        expected,
    )


def test_true_edge_expands_component():
    env = make_env()

    env.reset()

    observation, reward, terminated, truncated, info = (
        env.step(0)
    )

    assert reward == 1.0
    assert terminated is False
    assert truncated is False

    assert env.component_members == {
        0,
        1,
    }

    assert (0, 1) in env.accepted_edges

    assert info["component_size"] == 2


def test_false_edge_is_still_added():
    env = make_env(
        true_edges={
            (1, 2),
            (2, 3),
        }
    )

    env.reset()

    # 0-1 is false in this environment.
    _, reward, _, _, info = env.step(
        0
    )

    # Reward knows it is wrong...
    assert reward == -1.0

    # ...but transition does NOT reject it.
    assert (0, 1) in env.accepted_edges

    assert env.component_members == {
        0,
        1,
    }

    assert info["fp"] == 1


def test_selected_edge_becomes_masked():
    env = make_env()

    env.reset()
    env.step(0)

    mask = env.action_masks()

    assert bool(mask[0]) is False


def test_new_candidates_become_available_after_growth():
    env = make_env()

    env.reset()

    initial_mask = env.action_masks()

    # 1-2 cannot be selected while component={0}.
    assert bool(initial_mask[1]) is False

    env.step(0)

    new_mask = env.action_masks()

    # After selecting 0-1:
    #
    # component={0,1}
    #
    # Candidate 1 = 1-2 now becomes eligible.
    assert bool(new_mask[1]) is True

    # Candidate 4 = 1-3 also becomes eligible.
    assert bool(new_mask[4]) is True


def test_shared_candidate_topology():
    env = make_env()

    matrix = env.shared_candidate_matrix

    assert matrix.shape == (
        len(CANDIDATES),
        len(CANDIDATES),
    )

    # 0-1 and 1-2 share piece 1.
    assert matrix[0, 1] == 1.0

    # 0-1 and 2-3 share nothing.
    assert matrix[0, 3] == 0.0

    # Matrix must be symmetric.
    np.testing.assert_array_equal(
        matrix,
        matrix.T,
    )

    # No candidate is marked as sharing with itself.
    assert np.all(
        np.diag(matrix) == 0.0
    )


def test_episode_finishes_when_all_pieces_join():
    env = make_env()

    env.reset()

    # 0-1
    _, reward1, terminated, truncated, _ = (
        env.step(0)
    )

    assert reward1 == 1.0
    assert not terminated
    assert not truncated

    # 1-2
    _, reward2, terminated, truncated, _ = (
        env.step(1)
    )

    assert reward2 == 1.0
    assert not terminated
    assert not truncated

    # 2-3
    _, reward3, terminated, truncated, info = (
        env.step(3)
    )

    assert reward3 == 1.0
    assert terminated
    assert not truncated

    assert info["component_size"] == 4
    assert len(env.accepted_edges) == 3


def test_ground_truth_changes_reward_not_transition():
    """
    This is the critical no-transition-leakage test.

    Same candidates.
    Same anchor.
    Same action.

    Different ground truth may change reward/metrics,
    but observation transition and component state
    must remain identical.
    """

    env_true = make_env(
        true_edges={
            (0, 1),
            (1, 2),
            (2, 3),
        }
    )

    env_false = make_env(
        true_edges={
            (0, 2),
            (1, 2),
            (2, 3),
        }
    )

    obs_a, _ = env_true.reset()
    obs_b, _ = env_false.reset()

    np.testing.assert_allclose(
        obs_a,
        obs_b,
    )

    (
        obs_a,
        reward_a,
        terminated_a,
        truncated_a,
        _,
    ) = env_true.step(0)

    (
        obs_b,
        reward_b,
        terminated_b,
        truncated_b,
        _,
    ) = env_false.step(0)

    # Ground truth changes reward.
    assert reward_a == 1.0
    assert reward_b == -1.0

    # But it cannot change the environment transition.
    np.testing.assert_allclose(
        obs_a,
        obs_b,
    )

    assert (
        env_true.component_members
        == env_false.component_members
    )

    assert (
        env_true.accepted_edges
        == env_false.accepted_edges
    )

    assert terminated_a == terminated_b
    assert truncated_a == truncated_b


def test_observation_contains_no_true_edge_indicator():
    env_true = make_env(
        true_edges={
            (0, 1),
            (1, 2),
            (2, 3),
        }
    )

    env_other_truth = make_env(
        true_edges={
            (0, 2),
            (1, 3),
        }
    )

    obs_true, _ = env_true.reset()
    obs_other, _ = (
        env_other_truth.reset()
    )

    np.testing.assert_allclose(
        obs_true,
        obs_other,
    )
