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


def make_stats():
    return {
        "count": 0,
        "connect": 0,
        "skip": 0,
        "probability_sum": 0.0,
    }


def print_group(name, values):
    count = values["count"]

    if count == 0:
        print(
            f"{name:<36} "
            f"n=0"
        )
        return

    connect_rate = (
        values["connect"] / count
    )

    mean_probability = (
        values["probability_sum"] / count
    )

    print(
        f"{name:<36} "
        f"n={count:4d}  "
        f"mean_p={mean_probability:.3f}  "
        f"connect_rate={connect_rate:.3f}"
    )


def probability_bin(probability):
    if probability < 0.50:
        return "<0.50"

    if probability < 0.60:
        return "0.50-0.60"

    if probability < 0.70:
        return "0.60-0.70"

    if probability < 0.80:
        return "0.70-0.80"

    if probability < 0.90:
        return "0.80-0.90"

    return "0.90-1.00"


def main():
    model = MaskablePPO.load(
        MODEL_PATH,
        device="cpu",
    )

    env = CachedRollbackGraphEnv(
        cache_path=VALIDATION_CACHE,
        min_candidates_before_stop=50,
        sampling_mode="sequential",
    )

    groups = defaultdict(make_stats)
    mid_probability_groups = defaultdict(make_stats)
    probability_groups = defaultdict(make_stats)

    total_true = 0
    total_false = 0

    for _ in range(len(env.records)):
        observation, _ = env.reset()

        terminated = False
        truncated = False

        while not (terminated or truncated):
            candidate = (
                env.inner_env._current_candidate()
            )

            if candidate is None:
                break

            probability = float(
                observation[0]
            )

            same_component = int(
                observation[5] >= 0.5
            )

            edge = (
                candidate.piece_i,
                candidate.piece_j,
            )

            is_true = (
                edge in env.inner_env.true_edges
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

            # This diagnostic concerns edge-selection decisions.
            if action in (
                env.CONNECT,
                env.SKIP,
            ):
                label = (
                    "TRUE"
                    if is_true
                    else "FALSE"
                )

                key = (
                    label,
                    same_component,
                )

                values = groups[key]

                values["count"] += 1
                values["probability_sum"] += probability

                if action == env.CONNECT:
                    values["connect"] += 1
                else:
                    values["skip"] += 1

                if 0.55 <= probability < 0.75:
                    mid_values = (
                        mid_probability_groups[key]
                    )

                    mid_values["count"] += 1
                    mid_values[
                        "probability_sum"
                    ] += probability

                    if action == env.CONNECT:
                        mid_values["connect"] += 1
                    else:
                        mid_values["skip"] += 1

                probability_key = (
                    label,
                    same_component,
                    probability_bin(probability),
                )

                p_values = probability_groups[
                    probability_key
                ]

                p_values["count"] += 1
                p_values[
                    "probability_sum"
                ] += probability

                if action == env.CONNECT:
                    p_values["connect"] += 1
                else:
                    p_values["skip"] += 1

                if is_true:
                    total_true += 1
                else:
                    total_false += 1

            (
                observation,
                _,
                terminated,
                truncated,
                _,
            ) = env.step(action)

    print("=" * 84)
    print("TRUE/FALSE × GRAPH-STATE DIAGNOSTIC")
    print("=" * 84)

    print()
    print("All probabilities")
    print("-" * 84)

    for label in ("TRUE", "FALSE"):
        for state in (0, 1):
            print_group(
                (
                    f"{label}, "
                    f"same_component={state}"
                ),
                groups[(label, state)],
            )

    print()
    print(
        "Probability-controlled region: "
        "0.55 <= p < 0.75"
    )
    print("-" * 84)

    for label in ("TRUE", "FALSE"):
        for state in (0, 1):
            print_group(
                (
                    f"{label}, "
                    f"same_component={state}"
                ),
                mid_probability_groups[
                    (label, state)
                ],
            )

    print()
    print("Stratified probability bins")
    print("-" * 84)

    bins = [
        "<0.50",
        "0.50-0.60",
        "0.60-0.70",
        "0.70-0.80",
        "0.80-0.90",
        "0.90-1.00",
    ]

    for bin_name in bins:
        print()
        print(f"Probability {bin_name}")

        for label in ("TRUE", "FALSE"):
            for state in (0, 1):
                values = probability_groups[
                    (
                        label,
                        state,
                        bin_name,
                    )
                ]

                if values["count"] == 0:
                    continue

                print_group(
                    (
                        f"{label}, "
                        f"same_component={state}"
                    ),
                    values,
                )

    print()
    print("-" * 84)
    print(
        f"Evaluated true candidate decisions:  "
        f"{total_true}"
    )
    print(
        f"Evaluated false candidate decisions: "
        f"{total_false}"
    )


if __name__ == "__main__":
    main()
