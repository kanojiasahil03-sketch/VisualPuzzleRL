from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rollback_graph_env import RollbackGraphEnv


class CachedRollbackGraphEnv(gym.Env):
    """
    Sample puzzles from a precomputed candidate cache.

    PPO never receives:
        true_edges
        puzzle_index
        original image
        source coordinates

    true_edges are passed only to RollbackGraphEnv for reward
    calculation and evaluation.
    """

    metadata = {"render_modes": []}

    CONNECT = RollbackGraphEnv.CONNECT
    SKIP = RollbackGraphEnv.SKIP
    UNDO_LAST = RollbackGraphEnv.UNDO_LAST
    STOP = RollbackGraphEnv.STOP

    def __init__(
        self,
        cache_path: str | Path,
        min_candidates_before_stop: int = 10,
        max_steps: int | None = None,
        sampling_mode: str = "random",
    ):
        super().__init__()

        self.cache_path = Path(cache_path)

        if not self.cache_path.exists():
            raise FileNotFoundError(
                f"Cache not found: {self.cache_path}"
            )

        if sampling_mode not in {"random", "sequential"}:
            raise ValueError(
                "sampling_mode must be random or sequential"
            )

        data = json.loads(
            self.cache_path.read_text(encoding="utf-8")
        )

        self.split = data["split"]
        self.top_k = int(data["top_k"])
        self.records = data["puzzles"]

        if not self.records:
            raise ValueError("Cache contains no puzzles")

        self.min_candidates_before_stop = (
            min_candidates_before_stop
        )

        self.configured_max_steps = max_steps
        self.sampling_mode = sampling_mode

        self._cursor = 0
        self.inner_env: RollbackGraphEnv | None = None
        self.current_record_index = 0

        # Build one environment so spaces are immediately known.
        self._load_record(0)

        assert self.inner_env is not None

        self.action_space = self.inner_env.action_space
        self.observation_space = (
            self.inner_env.observation_space
        )

    def _convert_true_edges(
        self,
        record: dict,
    ) -> set[tuple[int, int]]:
        return {
            tuple(
                sorted(
                    (
                        int(edge["piece_i"]),
                        int(edge["piece_j"]),
                    )
                )
            )
            for edge in record["true_edges"]
        }

    def _load_record(
        self,
        record_index: int,
    ) -> None:
        self.current_record_index = record_index

        record = self.records[record_index]

        true_edges = self._convert_true_edges(record)

        number_of_pieces = int(
            record["number_of_valid_pieces"]
        )

        self.inner_env = RollbackGraphEnv(
            candidates=record["candidates"],
            true_edges=true_edges,
            number_of_pieces=number_of_pieces,
            max_steps=self.configured_max_steps,
            min_candidates_before_stop=(
                self.min_candidates_before_stop
            ),
        )

    def _choose_record(
        self,
        options: dict[str, Any] | None,
    ) -> int:
        if options is not None:
            if "record_index" in options:
                index = int(options["record_index"])

                if not 0 <= index < len(self.records):
                    raise IndexError(
                        "record_index outside cache"
                    )

                return index

        if self.sampling_mode == "sequential":
            index = self._cursor

            self._cursor = (
                self._cursor + 1
            ) % len(self.records)

            return index

        return int(
            self.np_random.integers(
                0,
                len(self.records),
            )
        )

    def _augment_info(
        self,
        info: dict,
    ) -> dict:
        record = self.records[
            self.current_record_index
        ]

        return {
            **info,
            "cache_split": self.split,
            "cache_record_index": (
                self.current_record_index
            ),
            "puzzle_index": int(
                record["puzzle_index"]
            ),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        super().reset(seed=seed)

        record_index = self._choose_record(
            options
        )

        self._load_record(record_index)

        assert self.inner_env is not None

        observation, info = self.inner_env.reset()

        return (
            observation,
            self._augment_info(info),
        )

    def step(self, action):
        assert self.inner_env is not None

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = self.inner_env.step(int(action))

        return (
            observation,
            reward,
            terminated,
            truncated,
            self._augment_info(info),
        )

    def action_masks(self) -> np.ndarray:
        assert self.inner_env is not None

        return self.inner_env.action_masks()
