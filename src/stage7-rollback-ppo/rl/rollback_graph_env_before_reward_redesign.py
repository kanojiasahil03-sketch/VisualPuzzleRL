from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class RankedCandidate:
    piece_i: int
    piece_j: int
    probability: float
    rank: int


class RollbackGraphEnv(gym.Env):
    """
    Sequential graph-construction environment.

    Actions
    -------
    0: CONNECT
    1: SKIP
    2: UNDO_LAST
    3: STOP

    Ground-truth adjacency is used only for reward and evaluation.
    It is never included in the observation.
    """

    metadata = {"render_modes": []}

    CONNECT = 0
    SKIP = 1
    UNDO_LAST = 2
    STOP = 3

    ACTION_NAMES = {
        CONNECT: "CONNECT",
        SKIP: "SKIP",
        UNDO_LAST: "UNDO_LAST",
        STOP: "STOP",
    }

    def __init__(
        self,
        candidates: Iterable[RankedCandidate | dict[str, Any]],
        true_edges: Iterable[tuple[int, int]],
        number_of_pieces: int,
        max_steps: int | None = None,
        min_candidates_before_stop: int = 10,
        terminal_reward_scale: float = 1.0,
        invalid_action_penalty: float = -0.10,
    ) -> None:
        super().__init__()

        if number_of_pieces < 2:
            raise ValueError("number_of_pieces must be at least 2")

        self.number_of_pieces = number_of_pieces
        self.candidates = self._normalise_candidates(candidates)

        if not self.candidates:
            raise ValueError("At least one candidate edge is required")

        self.true_edges = self._normalise_edge_set(true_edges)

        if not self.true_edges:
            raise ValueError("At least one true edge is required")

        self.maximum_possible_edges = number_of_pieces * (number_of_pieces - 1) // 2

        self.max_steps = (
            max_steps if max_steps is not None else len(self.candidates) * 3
        )

        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if min_candidates_before_stop < 0:
            raise ValueError(
                "min_candidates_before_stop cannot be negative"
            )

        # Clamping allows the same environment to be used with
        # small synthetic test candidate lists.
        self.min_candidates_before_stop = min(
            int(min_candidates_before_stop),
            len(self.candidates),
        )

        self.terminal_reward_scale = terminal_reward_scale

        self.invalid_action_penalty = invalid_action_penalty

        self.action_space = spaces.Discrete(4)

        # All ten observation values are normalised to [0, 1].
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(10,),
            dtype=np.float32,
        )

        self.current_candidate_index = 0
        self.accepted_edges: set[tuple[int, int]] = set()
        self.accepted_history: list[tuple[int, int]] = []
        self.steps_taken = 0
        self.terminated = False
        self.truncated = False

    def _normalise_candidates(
        self,
        candidates: Iterable[RankedCandidate | dict[str, Any]],
    ) -> list[RankedCandidate]:
        normalised: list[RankedCandidate] = []
        seen_pairs: set[tuple[int, int]] = set()

        for position, candidate in enumerate(
            candidates,
            start=1,
        ):
            if isinstance(candidate, dict):
                piece_i = int(candidate["piece_i"])
                piece_j = int(candidate["piece_j"])
                probability = float(candidate["probability"])
                rank = int(candidate.get("rank", position))
            else:
                piece_i = int(candidate.piece_i)
                piece_j = int(candidate.piece_j)
                probability = float(candidate.probability)
                rank = int(candidate.rank)

            if piece_i == piece_j:
                raise ValueError("Candidate edges cannot be self-pairs")

            if not (
                0 <= piece_i < self.number_of_pieces
                and 0 <= piece_j < self.number_of_pieces
            ):
                raise ValueError("Candidate contains an invalid piece index")

            pair = tuple(sorted((piece_i, piece_j)))

            if pair in seen_pairs:
                raise ValueError(f"Duplicate candidate pair: {pair}")

            if not 0.0 <= probability <= 1.0:
                raise ValueError("Candidate probability must be in [0, 1]")

            seen_pairs.add(pair)

            normalised.append(
                RankedCandidate(
                    piece_i=pair[0],
                    piece_j=pair[1],
                    probability=probability,
                    rank=rank,
                )
            )

        probabilities = [candidate.probability for candidate in normalised]

        if probabilities != sorted(
            probabilities,
            reverse=True,
        ):
            raise ValueError(
                "Candidates must be sorted from highest " "to lowest probability"
            )

        return normalised

    def _normalise_edge_set(
        self,
        edges: Iterable[tuple[int, int]],
    ) -> set[tuple[int, int]]:
        normalised: set[tuple[int, int]] = set()

        for piece_i, piece_j in edges:
            piece_i = int(piece_i)
            piece_j = int(piece_j)

            if piece_i == piece_j:
                raise ValueError("Edges cannot contain self-pairs")

            if not (
                0 <= piece_i < self.number_of_pieces
                and 0 <= piece_j < self.number_of_pieces
            ):
                raise ValueError("Edge contains an invalid piece index")

            normalised.add(tuple(sorted((piece_i, piece_j))))

        return normalised

    def _graph_metrics(self) -> dict[str, float | int]:
        true_positive = len(self.accepted_edges & self.true_edges)

        false_positive = len(self.accepted_edges - self.true_edges)

        false_negative = len(self.true_edges - self.accepted_edges)

        precision = true_positive / max(
            true_positive + false_positive,
            1,
        )

        recall = true_positive / max(
            true_positive + false_negative,
            1,
        )

        f1 = (
            2.0
            * precision
            * recall
            / max(
                precision + recall,
                1e-12,
            )
        )

        return {
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def _component_information(
        self,
    ) -> tuple[list[int], int, int]:
        adjacency = [set() for _ in range(self.number_of_pieces)]

        for piece_i, piece_j in self.accepted_edges:
            adjacency[piece_i].add(piece_j)
            adjacency[piece_j].add(piece_i)

        component_labels = [-1] * self.number_of_pieces
        component_sizes: list[int] = []

        component_id = 0

        for start in range(self.number_of_pieces):
            if component_labels[start] != -1:
                continue

            stack = [start]
            component_labels[start] = component_id
            size = 0

            while stack:
                node = stack.pop()
                size += 1

                for neighbour in adjacency[node]:
                    if component_labels[neighbour] == -1:
                        component_labels[neighbour] = component_id
                        stack.append(neighbour)

            component_sizes.append(size)
            component_id += 1

        number_of_components = len(component_sizes)
        largest_component_size = max(component_sizes)

        return (
            component_labels,
            number_of_components,
            largest_component_size,
        )

    def _degrees(self) -> list[int]:
        degrees = [0] * self.number_of_pieces

        for piece_i, piece_j in self.accepted_edges:
            degrees[piece_i] += 1
            degrees[piece_j] += 1

        return degrees

    def _current_candidate(
        self,
    ) -> RankedCandidate | None:
        if self.current_candidate_index >= len(self.candidates):
            return None

        return self.candidates[self.current_candidate_index]

    def _get_observation(self) -> np.ndarray:
        candidate = self._current_candidate()

        degrees = self._degrees()

        (
            component_labels,
            number_of_components,
            largest_component_size,
        ) = self._component_information()

        accepted_fraction = len(self.accepted_edges) / self.maximum_possible_edges

        undo_available = 1.0 if self.accepted_history else 0.0

        if candidate is None:
            probability = 0.0
            rank_fraction = 1.0
            remaining_fraction = 0.0
            degree_i = 0.0
            degree_j = 0.0
            same_component = 0.0
        else:
            probability = candidate.probability

            rank_fraction = candidate.rank / len(self.candidates)

            remaining_fraction = (
                len(self.candidates) - self.current_candidate_index
            ) / len(self.candidates)

            degree_i = degrees[candidate.piece_i] / max(self.number_of_pieces - 1, 1)

            degree_j = degrees[candidate.piece_j] / max(self.number_of_pieces - 1, 1)

            same_component = float(
                component_labels[candidate.piece_i]
                == component_labels[candidate.piece_j]
            )

        observation = np.array(
            [
                probability,
                rank_fraction,
                remaining_fraction,
                degree_i,
                degree_j,
                same_component,
                accepted_fraction,
                number_of_components / self.number_of_pieces,
                largest_component_size / self.number_of_pieces,
                undo_available,
            ],
            dtype=np.float32,
        )

        return observation

    def _get_info(self) -> dict[str, Any]:
        metrics = self._graph_metrics()
        candidate = self._current_candidate()

        return {
            "candidate_index": self.current_candidate_index,
            "processed_candidate_count": (
                self.current_candidate_index
            ),
            "min_candidates_before_stop": (
                self.min_candidates_before_stop
            ),
            "stop_allowed": bool(
                self.action_masks()[self.STOP]
            ),
            "candidate": (
                None
                if candidate is None
                else {
                    "piece_i": candidate.piece_i,
                    "piece_j": candidate.piece_j,
                    "probability": candidate.probability,
                    "rank": candidate.rank,
                }
            ),
            "accepted_edges": sorted(self.accepted_edges),
            "accepted_edge_count": len(self.accepted_edges),
            "steps_taken": self.steps_taken,
            **metrics,
        }

    def action_masks(self) -> np.ndarray:
        """
        Compatible with sb3-contrib MaskablePPO.
        """
        has_candidate = (
            self.current_candidate_index
            < len(self.candidates)
        )

        stop_allowed = (
            self.current_candidate_index
            >= self.min_candidates_before_stop
        )

        return np.array(
            [
                has_candidate,
                has_candidate,
                bool(self.accepted_history),
                stop_allowed,
            ],
            dtype=bool,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        self.current_candidate_index = 0
        self.accepted_edges = set()
        self.accepted_history = []
        self.steps_taken = 0
        self.terminated = False
        self.truncated = False

        return self._get_observation(), self._get_info()

    def step(
        self,
        action: int,
    ) -> tuple[
        np.ndarray,
        float,
        bool,
        bool,
        dict[str, Any],
    ]:
        if self.terminated or self.truncated:
            raise RuntimeError("Episode has finished. Call reset().")

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        action = int(action)

        # MaskablePPO should never select a masked action, but
        # enforcing the mask here makes direct/manual use safe.
        if not bool(self.action_masks()[action]):
            self.steps_taken += 1

            reward = float(
                self.invalid_action_penalty
            )

            if self.steps_taken >= self.max_steps:
                self.truncated = True

                final_f1 = float(
                    self._graph_metrics()["f1"]
                )

                reward += (
                    self.terminal_reward_scale
                    * final_f1
                )

            return (
                self._get_observation(),
                reward,
                self.terminated,
                self.truncated,
                self._get_info(),
            )

        self.steps_taken += 1

        before_f1 = float(self._graph_metrics()["f1"])

        reward = 0.0
        candidate = self._current_candidate()

        if action == self.CONNECT:
            if candidate is None:
                reward = self.invalid_action_penalty
            else:
                edge = (
                    candidate.piece_i,
                    candidate.piece_j,
                )

                self.accepted_edges.add(edge)
                self.accepted_history.append(edge)
                self.current_candidate_index += 1

                # Small immediate reward signal.
                reward += 0.05 if edge in self.true_edges else -0.05

        elif action == self.SKIP:
            if candidate is None:
                reward = self.invalid_action_penalty
            else:
                edge = (
                    candidate.piece_i,
                    candidate.piece_j,
                )

                self.current_candidate_index += 1

                reward += -0.01 if edge in self.true_edges else 0.01

        elif action == self.UNDO_LAST:
            if not self.accepted_history:
                reward = self.invalid_action_penalty
            else:
                removed_edge = self.accepted_history.pop()

                self.accepted_edges.remove(removed_edge)

                reward += -0.05 if removed_edge in self.true_edges else 0.05

                # UNDO does not advance the candidate index.

        elif action == self.STOP:
            self.terminated = True

        after_f1 = float(self._graph_metrics()["f1"])

        reward += after_f1 - before_f1

        if self.current_candidate_index >= len(self.candidates):
            self.terminated = True

        if self.steps_taken >= self.max_steps and not self.terminated:
            self.truncated = True

        if self.terminated or self.truncated:
            reward += self.terminal_reward_scale * after_f1

        return (
            self._get_observation(),
            float(reward),
            self.terminated,
            self.truncated,
            self._get_info(),
        )
