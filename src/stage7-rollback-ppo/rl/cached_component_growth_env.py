from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym

from component_growth_env import ComponentGrowthEnv


class CachedComponentGrowthEnv(gym.Env):
    """
    Loads frozen spatial candidates + truth-free corner anchors
    and exposes ComponentGrowthEnv as a normal Gymnasium env.

    Ground truth from the spatial cache is passed only to the inner
    environment for reward/evaluation.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        candidate_cache_path: str | Path,
        anchor_cache_path: str | Path,
        mode: str = "random",
        seed: int = 42,
    ) -> None:
        super().__init__()

        if mode not in {"random", "sequential"}:
            raise ValueError(
                "mode must be 'random' or 'sequential'"
            )

        self.candidate_cache_path = Path(
            candidate_cache_path
        ).expanduser().resolve()

        self.anchor_cache_path = Path(
            anchor_cache_path
        ).expanduser().resolve()

        self.mode = mode
        self.seed_value = int(seed)

        self.candidate_payload = json.loads(
            self.candidate_cache_path.read_text(
                encoding="utf-8"
            )
        )

        self.anchor_payload = json.loads(
            self.anchor_cache_path.read_text(
                encoding="utf-8"
            )
        )

        candidate_split = self.candidate_payload.get(
            "split"
        )

        anchor_split = self.anchor_payload.get(
            "split"
        )

        if candidate_split != anchor_split:
            raise ValueError(
                "Candidate and anchor cache splits differ: "
                f"{candidate_split!r} vs {anchor_split!r}"
            )

        self.split = str(candidate_split)

        self.candidate_records = {
            int(record["puzzle_index"]): record
            for record in self.candidate_payload["puzzles"]
        }

        self.anchor_records = {
            int(record["puzzle_index"]): record
            for record in self.anchor_payload["puzzles"]
        }

        candidate_indices = set(
            self.candidate_records
        )

        anchor_indices = set(
            self.anchor_records
        )

        if candidate_indices != anchor_indices:
            missing_anchors = sorted(
                candidate_indices - anchor_indices
            )

            missing_candidates = sorted(
                anchor_indices - candidate_indices
            )

            raise ValueError(
                "Candidate/anchor puzzle indices do not match. "
                f"Missing anchors={missing_anchors[:10]}, "
                f"missing candidates={missing_candidates[:10]}"
            )

        self.puzzle_indices = sorted(
            candidate_indices
        )

        if not self.puzzle_indices:
            raise RuntimeError(
                "No cached puzzles found"
            )

        self._sequence_position = 0
        self.current_puzzle_index: int | None = None
        self.inner_env: ComponentGrowthEnv | None = None

        # Build one environment so Gym spaces are known immediately.
        self._load_puzzle(
            self.puzzle_indices[0]
        )

        self.action_space = (
            self.inner_env.action_space
        )

        self.observation_space = (
            self.inner_env.observation_space
        )

    @staticmethod
    def _convert_true_edges(
        edges,
    ) -> set[tuple[int, int]]:
        """Convert cached true-edge records to normalised tuples."""
        converted = set()

        for edge in edges:
            if isinstance(edge, dict):
                piece_i = int(edge["piece_i"])
                piece_j = int(edge["piece_j"])
            else:
                # Backwards-compatible support for [i, j].
                piece_i = int(edge[0])
                piece_j = int(edge[1])

            if piece_i == piece_j:
                raise ValueError(
                    f"Self-edge found in true edges: {edge}"
                )

            converted.add(
                tuple(sorted((piece_i, piece_j)))
            )

        return converted

    def _load_puzzle(
        self,
        puzzle_index: int,
    ) -> None:
        candidate_record = (
            self.candidate_records[puzzle_index]
        )

        anchor_record = (
            self.anchor_records[puzzle_index]
        )

        number_of_pieces = int(
            candidate_record[
                "number_of_valid_pieces"
            ]
        )

        anchor_piece_id = int(
            anchor_record["anchor_piece_id"]
        )

        if int(
            anchor_record["number_of_pieces"]
        ) != number_of_pieces:
            raise ValueError(
                f"Piece-count mismatch for puzzle "
                f"{puzzle_index}"
            )

        env = ComponentGrowthEnv(
            candidates=candidate_record[
                "candidates"
            ],
            true_edges=self._convert_true_edges(
                candidate_record["true_edges"]
            ),
            number_of_pieces=number_of_pieces,
            anchor_piece_id=anchor_piece_id,
        )

        # PPO requires constant spaces across puzzles.
        if self.inner_env is not None:
            if (
                env.action_space
                != self.action_space
            ):
                raise ValueError(
                    "Action space changed between puzzles"
                )

            if (
                env.observation_space.shape
                != self.observation_space.shape
            ):
                raise ValueError(
                    "Observation shape changed between puzzles"
                )

        self.inner_env = env
        self.current_puzzle_index = int(
            puzzle_index
        )

    def _choose_puzzle_index(
        self,
    ) -> int:
        if self.mode == "sequential":
            puzzle_index = self.puzzle_indices[
                self._sequence_position
            ]

            self._sequence_position = (
                self._sequence_position + 1
            ) % len(self.puzzle_indices)

            return puzzle_index

        position = int(
            self.np_random.integers(
                0,
                len(self.puzzle_indices),
            )
        )

        return self.puzzle_indices[position]

    def _augment_info(
        self,
        info: dict[str, Any],
    ) -> dict[str, Any]:
        if self.current_puzzle_index is None:
            return info

        anchor_record = self.anchor_records[
            self.current_puzzle_index
        ]

        return {
            **info,
            "split": self.split,
            "puzzle_index": (
                self.current_puzzle_index
            ),
            "puzzle_name": anchor_record.get(
                "puzzle_name"
            ),
            "detected_anchor_piece_id": int(
                anchor_record[
                    "anchor_piece_id"
                ]
            ),
            "detected_corner_type": (
                anchor_record[
                    "corner_type"
                ]
            ),
            "detected_corner_score": float(
                anchor_record[
                    "corner_score"
                ]
            ),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        super().reset(seed=seed)

        puzzle_index = (
            self._choose_puzzle_index()
        )

        self._load_puzzle(
            puzzle_index
        )

        obs, info = self.inner_env.reset()

        return (
            obs,
            self._augment_info(info),
        )

    def step(
        self,
        action: int,
    ):
        if self.inner_env is None:
            raise RuntimeError(
                "Environment not initialised"
            )

        (
            obs,
            reward,
            terminated,
            truncated,
            info,
        ) = self.inner_env.step(
            int(action)
        )

        return (
            obs,
            reward,
            terminated,
            truncated,
            self._augment_info(info),
        )

    def action_masks(self):
        if self.inner_env is None:
            raise RuntimeError(
                "Environment not initialised"
            )

        return self.inner_env.action_masks()

    def render(self):
        return None
