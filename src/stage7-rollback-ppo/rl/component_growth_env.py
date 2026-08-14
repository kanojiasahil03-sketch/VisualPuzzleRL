from __future__ import annotations

from typing import Any, Iterable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rollback_graph_env import (
    RankedCandidate,
    RollbackGraphEnv,
)


class ComponentGrowthEnv(gym.Env):
    """
    Corner-anchored component-growth environment.

    Phase 1 goal
    ------------
    Start from one externally supplied anchor piece and repeatedly
    select a candidate edge that joins the current assembled component
    to exactly one currently unattached piece.

    There is:
        - no SKIP action
        - no REJECT action
        - no UNDO action
        - no STOP action in Phase 1

    Unselected candidates remain available.

    Ground truth is used ONLY for:
        - reward
        - evaluation metrics

    Ground truth does NOT affect:
        - observations
        - action masks
        - graph transitions
        - component membership
    """

    metadata = {"render_modes": []}

    # Reuse already-tested generic graph helpers from RollbackGraphEnv.
    _normalise_candidates = (
        RollbackGraphEnv._normalise_candidates
    )
    _normalise_edge_set = (
        RollbackGraphEnv._normalise_edge_set
    )
    _graph_metrics = (
        RollbackGraphEnv._graph_metrics
    )
    _component_information = (
        RollbackGraphEnv._component_information
    )
    _degrees = (
        RollbackGraphEnv._degrees
    )

    CANDIDATE_FEATURES = 7
    GLOBAL_FEATURES = 2

    def __init__(
        self,
        candidates: Iterable[
            RankedCandidate | dict[str, Any]
        ],
        true_edges: Iterable[tuple[int, int]] | None,
        number_of_pieces: int,
        anchor_piece_id: int,
        max_steps: int | None = None,
        invalid_action_penalty: float = -1.0,
    ) -> None:
        super().__init__()

        if number_of_pieces < 2:
            raise ValueError(
                "number_of_pieces must be at least 2"
            )

        self.number_of_pieces = int(
            number_of_pieces
        )

        self.anchor_piece_id = int(
            anchor_piece_id
        )

        if not (
            0
            <= self.anchor_piece_id
            < self.number_of_pieces
        ):
            raise ValueError(
                "anchor_piece_id is outside puzzle"
            )

        self.candidates = (
            self._normalise_candidates(
                candidates
            )
        )

        if not self.candidates:
            raise ValueError(
                "At least one candidate is required"
            )

        # Ground truth is available during training/evaluation,
        # but must NOT be required during real inference.
        self.has_ground_truth = (
            true_edges is not None
        )

        if self.has_ground_truth:
            self.true_edges = (
                self._normalise_edge_set(
                    true_edges
                )
            )

            if not self.true_edges:
                raise ValueError(
                    "At least one true edge is required "
                    "when ground truth is provided"
                )

        else:
            # Real inference mode.
            # No true adjacency is available to the agent.
            self.true_edges = set()

        self.number_of_candidates = len(
            self.candidates
        )

        self.maximum_possible_edges = (
            self.number_of_pieces
            * (self.number_of_pieces - 1)
            // 2
        )

        self.max_steps = (
            int(max_steps)
            if max_steps is not None
            else self.number_of_pieces * 2
        )

        if self.max_steps <= 0:
            raise ValueError(
                "max_steps must be positive"
            )

        self.invalid_action_penalty = float(
            invalid_action_penalty
        )

        # One action for every candidate edge.
        self.action_space = spaces.Discrete(
            self.number_of_candidates
        )

        # Per candidate:
        #   1 probability
        #   2 rank fraction
        #   3 selected
        #   4 fraction of endpoints already in component
        #   5 minimum endpoint degree
        #   6 maximum endpoint degree
        #   7 currently eligible
        #
        # Plus:
        #   K x K shared-piece candidate topology matrix
        #
        # Plus two global features:
        #   component size fraction
        #   selected edge fraction
        self.observation_size = (
            self.number_of_candidates
            * self.CANDIDATE_FEATURES
            + self.number_of_candidates
            * self.number_of_candidates
            + self.GLOBAL_FEATURES
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.observation_size,),
            dtype=np.float32,
        )

        # Static candidate topology.
        self.shared_candidate_matrix = (
            self._build_shared_candidate_matrix()
        )

        self.accepted_edges: set[
            tuple[int, int]
        ] = set()

        self.selected_candidate_indices: set[
            int
        ] = set()

        self.component_members: set[int] = {
            self.anchor_piece_id
        }

        self.steps_taken = 0
        self.terminated = False
        self.truncated = False

    def _build_shared_candidate_matrix(
        self,
    ) -> np.ndarray:
        """
        Candidate-to-candidate topology.

        matrix[i, j] = 1 when candidate i and candidate j
        share one original puzzle piece.

        No piece ID itself is exposed to PPO.
        """
        k = self.number_of_candidates

        matrix = np.zeros(
            (k, k),
            dtype=np.float32,
        )

        candidate_sets = [
            {
                candidate.piece_i,
                candidate.piece_j,
            }
            for candidate in self.candidates
        ]

        for i in range(k):
            for j in range(i + 1, k):
                shared = bool(
                    candidate_sets[i]
                    & candidate_sets[j]
                )

                if shared:
                    matrix[i, j] = 1.0
                    matrix[j, i] = 1.0

        return matrix

    def _candidate_is_eligible(
        self,
        candidate_index: int,
    ) -> bool:
        """
        A Phase-1 action is eligible exactly when the edge
        connects one component member to one unattached piece.
        """
        if (
            candidate_index
            in self.selected_candidate_indices
        ):
            return False

        candidate = self.candidates[
            candidate_index
        ]

        i_inside = (
            candidate.piece_i
            in self.component_members
        )

        j_inside = (
            candidate.piece_j
            in self.component_members
        )

        # XOR: exactly one endpoint must already
        # belong to the component.
        return bool(i_inside ^ j_inside)

    def action_masks(self) -> np.ndarray:
        return np.asarray(
            [
                self._candidate_is_eligible(
                    index
                )
                for index
                in range(
                    self.number_of_candidates
                )
            ],
            dtype=bool,
        )

    def _get_observation(
        self,
    ) -> np.ndarray:
        degrees = self._degrees()

        max_degree = max(
            self.number_of_pieces - 1,
            1,
        )

        candidate_features: list[
            float
        ] = []

        for index, candidate in enumerate(
            self.candidates
        ):
            i_inside = float(
                candidate.piece_i
                in self.component_members
            )

            j_inside = float(
                candidate.piece_j
                in self.component_members
            )

            component_endpoint_fraction = (
                i_inside + j_inside
            ) / 2.0

            degree_i = (
                degrees[candidate.piece_i]
                / max_degree
            )

            degree_j = (
                degrees[candidate.piece_j]
                / max_degree
            )

            min_degree = min(
                degree_i,
                degree_j,
            )

            max_endpoint_degree = max(
                degree_i,
                degree_j,
            )

            selected = float(
                index
                in self.selected_candidate_indices
            )

            eligible = float(
                self._candidate_is_eligible(
                    index
                )
            )

            rank_fraction = (
                candidate.rank
                / self.number_of_candidates
            )

            candidate_features.extend(
                [
                    float(
                        candidate.probability
                    ),
                    float(rank_fraction),
                    selected,
                    float(
                        component_endpoint_fraction
                    ),
                    float(min_degree),
                    float(
                        max_endpoint_degree
                    ),
                    eligible,
                ]
            )

        component_size_fraction = (
            len(self.component_members)
            / self.number_of_pieces
        )

        selected_edge_fraction = (
            len(self.accepted_edges)
            / max(
                self.number_of_pieces - 1,
                1,
            )
        )

        observation = np.concatenate(
            [
                np.asarray(
                    candidate_features,
                    dtype=np.float32,
                ),
                self.shared_candidate_matrix.reshape(
                    -1
                ),
                np.asarray(
                    [
                        component_size_fraction,
                        selected_edge_fraction,
                    ],
                    dtype=np.float32,
                ),
            ]
        )

        return observation.astype(
            np.float32,
            copy=False,
        )

    def _get_info(
        self,
    ) -> dict[str, Any]:
        if self.has_ground_truth:
            metrics = self._graph_metrics()
        else:
            metrics = {}

        return {
            **metrics,
            "ground_truth_available": (
                self.has_ground_truth
            ),
            "anchor_piece_id": (
                self.anchor_piece_id
            ),
            "component_size": len(
                self.component_members
            ),
            "number_of_pieces": (
                self.number_of_pieces
            ),
            "accepted_edges": len(
                self.accepted_edges
            ),
            "steps_taken": self.steps_taken,
            "stalled": (
                not self.terminated
                and not bool(
                    self.action_masks().any()
                )
            ),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        super().reset(seed=seed)

        # Allow a caller to provide a different
        # non-privileged anchor at reset.
        if (
            options is not None
            and "anchor_piece_id" in options
        ):
            anchor = int(
                options["anchor_piece_id"]
            )

            if not (
                0
                <= anchor
                < self.number_of_pieces
            ):
                raise ValueError(
                    "anchor_piece_id is outside puzzle"
                )

            self.anchor_piece_id = anchor

        self.accepted_edges = set()
        self.selected_candidate_indices = set()

        self.component_members = {
            self.anchor_piece_id
        }

        self.steps_taken = 0
        self.terminated = False
        self.truncated = False

        return (
            self._get_observation(),
            self._get_info(),
        )

    def step(
        self,
        action: int,
    ):
        if self.terminated or self.truncated:
            raise RuntimeError(
                "Episode has finished. Call reset()."
            )

        action = int(action)

        if not self.action_space.contains(
            action
        ):
            raise ValueError(
                f"Invalid action: {action}"
            )

        self.steps_taken += 1

        if not bool(
            self.action_masks()[action]
        ):
            reward = (
                self.invalid_action_penalty
            )

            if (
                self.steps_taken
                >= self.max_steps
            ):
                self.truncated = True

            return (
                self._get_observation(),
                float(reward),
                self.terminated,
                self.truncated,
                self._get_info(),
            )

        candidate = self.candidates[action]

        edge = tuple(
            sorted(
                (
                    candidate.piece_i,
                    candidate.piece_j,
                )
            )
        )

        if self.has_ground_truth:
            before_metrics = (
                self._graph_metrics()
            )

            before_utility = float(
                before_metrics["tp"]
                - before_metrics["fp"]
            )
        else:
            before_utility = 0.0

        # IMPORTANT:
        # The edge is ALWAYS added.
        #
        # Ground truth does not decide whether the
        # transition succeeds.
        self.accepted_edges.add(edge)

        self.selected_candidate_indices.add(
            action
        )

        # Because action mask guarantees exactly one
        # endpoint is already inside, this expands the
        # anchored component by exactly one piece.
        self.component_members.add(
            candidate.piece_i
        )
        self.component_members.add(
            candidate.piece_j
        )

        if self.has_ground_truth:
            after_metrics = (
                self._graph_metrics()
            )

            after_utility = float(
                after_metrics["tp"]
                - after_metrics["fp"]
            )

            # Training/evaluation reward:
            #
            # true selected edge  -> +1
            # false selected edge -> -1
            reward = (
                after_utility
                - before_utility
            )

        else:
            # Real inference:
            # reward is irrelevant because PPO weights
            # are frozen and no learning occurs.
            reward = 0.0

        if (
            len(self.component_members)
            == self.number_of_pieces
        ):
            self.terminated = True

        elif (
            not self.action_masks().any()
        ):
            # Candidate graph cannot reach another
            # unattached piece from the current component.
            self.truncated = True

        elif (
            self.steps_taken
            >= self.max_steps
        ):
            self.truncated = True

        return (
            self._get_observation(),
            float(reward),
            self.terminated,
            self.truncated,
            self._get_info(),
        )
