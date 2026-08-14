from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO


ROOT = Path(__file__).resolve().parents[1]

RL_DIR = ROOT / "rl"

if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from cached_rollback_graph_env import (
    CachedRollbackGraphEnv,
)


MODEL_PATH = (
    ROOT
    / "models"
    / "rollback_ppo_smoke_utility_v1.zip"
)

VALIDATION_CACHE = (
    ROOT
    / "data"
    / "spatial_candidate_cache"
    / "validation_top50.json"
)


def probability_bin(
    probability: float,
) -> str:
    lower = np.floor(
        probability * 10
    ) / 10

    upper = min(
        lower + 0.1,
        1.0,
    )

    return f"{lower:.1f}-{upper:.1f}"


def main() -> None:
    model = MaskablePPO.load(
        MODEL_PATH,
        device="cpu",
    )

    env = CachedRollbackGraphEnv(
        cache_path=VALIDATION_CACHE,
        min_candidates_before_stop=50,
        sampling_mode="sequential",
    )

    probability_stats = defaultdict(
        lambda: {
            "connect": 0,
            "skip": 0,
        }
    )

    component_stats = defaultdict(
        lambda: {
            "connect": 0,
            "skip": 0,
        }
    )

    matched_stats = defaultdict(
        lambda: {
            "connect": 0,
            "skip": 0,
        }
    )

    total_actions = {
        "CONNECT": 0,
        "SKIP": 0,
        "UNDO_LAST": 0,
        "STOP": 0,
    }

    for _ in range(len(env.records)):
        observation, _ = env.reset()

        terminated = False
        truncated = False

        while not (
            terminated or truncated
        ):
            probability = float(
                observation[0]
            )

            same_component = int(
                observation[5] >= 0.5
            )

            degree_i = float(
                observation[3]
            )

            degree_j = float(
                observation[4]
            )

            bin_name = probability_bin(
                probability
            )

            mask = env.action_masks()

            action, _ = model.predict(
                observation,
                action_masks=mask,
                deterministic=True,
            )

            action = int(
                np.asarray(action).item()
            )

            if action == env.CONNECT:
                name = "CONNECT"

                probability_stats[
                    bin_name
                ]["connect"] += 1

                component_stats[
                    same_component
                ]["connect"] += 1

                if 0.55 <= probability < 0.75:
                    key = (
                        same_component,
                        round(
                            degree_i + degree_j,
                            1,
                        ),
                    )

                    matched_stats[
                        key
                    ]["connect"] += 1

            elif action == env.SKIP:
                name = "SKIP"

                probability_stats[
                    bin_name
                ]["skip"] += 1

                component_stats[
                    same_component
                ]["skip"] += 1

                if 0.55 <= probability < 0.75:
                    key = (
                        same_component,
                        round(
                            degree_i + degree_j,
                            1,
                        ),
                    )

                    matched_stats[
                        key
                    ]["skip"] += 1

            elif action == env.UNDO_LAST:
                name = "UNDO_LAST"

            else:
                name = "STOP"

            total_actions[name] += 1

            (
                observation,
                _,
                terminated,
                truncated,
                _,
            ) = env.step(action)

    print("=" * 72)
    print("PPO POLICY DIAGNOSTIC")
    print("=" * 72)

    print()
    print("Total actions")
    print("-" * 72)

    for name, count in total_actions.items():
        print(
            f"{name:<12} {count}"
        )

    print()
    print("CONNECT rate by probability")
    print("-" * 72)

    for key in sorted(
        probability_stats.keys()
    ):
        values = probability_stats[key]

        total = (
            values["connect"]
            + values["skip"]
        )

        rate = (
            values["connect"]
            / total
            if total
            else 0.0
        )

        print(
            f"{key:<10} "
            f"n={total:4d}  "
            f"connect_rate={rate:.3f}"
        )

    print()
    print(
        "CONNECT rate by same-component state"
    )
    print("-" * 72)

    for state in (0, 1):
        values = component_stats[state]

        total = (
            values["connect"]
            + values["skip"]
        )

        rate = (
            values["connect"]
            / total
            if total
            else 0.0
        )

        print(
            f"same_component={state}: "
            f"n={total:4d}  "
            f"connect_rate={rate:.3f}"
        )

    print()
    print(
        "Mid-probability graph-state behaviour "
        "(0.55 <= p < 0.75)"
    )
    print("-" * 72)

    for key in sorted(
        matched_stats.keys()
    ):
        same_component, degree_sum = key

        values = matched_stats[key]

        total = (
            values["connect"]
            + values["skip"]
        )

        if total < 5:
            continue

        rate = (
            values["connect"]
            / total
        )

        print(
            f"same_component="
            f"{same_component}  "
            f"degree_sum={degree_sum:.1f}  "
            f"n={total:3d}  "
            f"connect_rate={rate:.3f}"
        )


if __name__ == "__main__":
    main()
