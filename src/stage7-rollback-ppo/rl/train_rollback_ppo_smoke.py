from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from sb3_contrib import MaskablePPO


STAGE7_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = STAGE7_ROOT / "rl"

if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from cached_rollback_graph_env import CachedRollbackGraphEnv


TRAIN_CACHE = (
    STAGE7_ROOT
    / "data"
    / "spatial_candidate_cache"
    / "train_top50.json"
)

VALIDATION_CACHE = (
    STAGE7_ROOT
    / "data"
    / "spatial_candidate_cache"
    / "validation_top50.json"
)

MODEL_DIR = STAGE7_ROOT / "models"


def evaluate_policy(
    model: MaskablePPO,
    number_of_episodes: int = 20,
) -> None:
    env = CachedRollbackGraphEnv(
        cache_path=VALIDATION_CACHE,
        min_candidates_before_stop=50,
        sampling_mode="sequential",
    )

    f1_values = []
    precision_values = []
    recall_values = []
    accepted_values = []
    step_values = []

    action_counts = Counter()

    print()
    print("=" * 72)
    print("SMOKE VALIDATION")
    print("=" * 72)

    for episode in range(number_of_episodes):
        observation, info = env.reset()

        terminated = False
        truncated = False

        while not (terminated or truncated):
            mask = env.action_masks()

            action, _ = model.predict(
                observation,
                action_masks=mask,
                deterministic=True,
            )

            action_int = int(np.asarray(action).item())

            if action_int == env.CONNECT:
                action_name = "CONNECT"
            elif action_int == env.SKIP:
                action_name = "SKIP"
            elif action_int == env.UNDO_LAST:
                action_name = "UNDO_LAST"
            elif action_int == env.STOP:
                action_name = "STOP"
            else:
                action_name = "UNKNOWN"

            action_counts[action_name] += 1

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action_int)

        f1_values.append(float(info["f1"]))
        precision_values.append(
            float(info["precision"])
        )
        recall_values.append(
            float(info["recall"])
        )
        accepted_values.append(
            int(info["accepted_edge_count"])
        )
        step_values.append(
            int(info["steps_taken"])
        )

        puzzle_index = int(info["puzzle_index"])
        final_f1 = float(info["f1"])
        final_precision = float(info["precision"])
        final_recall = float(info["recall"])
        accepted_count = int(
            info["accepted_edge_count"]
        )
        steps_taken = int(info["steps_taken"])

        print(
            "Episode {:02d}: puzzle={:3d}  "
            "F1={:.4f}  P={:.4f}  R={:.4f}  "
            "accepted={:2d}  steps={:3d}".format(
                episode + 1,
                puzzle_index,
                final_f1,
                final_precision,
                final_recall,
                accepted_count,
                steps_taken,
            )
        )

    print()
    print("-" * 72)

    print(
        "Mean validation F1:        {:.4f}".format(
            float(np.mean(f1_values))
        )
    )

    print(
        "Mean validation precision: {:.4f}".format(
            float(np.mean(precision_values))
        )
    )

    print(
        "Mean validation recall:    {:.4f}".format(
            float(np.mean(recall_values))
        )
    )

    print(
        "Mean accepted edges:        {:.2f}".format(
            float(np.mean(accepted_values))
        )
    )

    print(
        "Mean episode steps:         {:.2f}".format(
            float(np.mean(step_values))
        )
    )

    print()
    print("Action counts:")

    for name in (
        "CONNECT",
        "SKIP",
        "UNDO_LAST",
        "STOP",
    ):
        print(
            "  {:<10} {}".format(
                name,
                action_counts[name],
            )
        )


def main() -> None:
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_env = CachedRollbackGraphEnv(
        cache_path=TRAIN_CACHE,
        min_candidates_before_stop=50,
        sampling_mode="random",
    )

    print("=" * 72)
    print("ROLLBACK MASKABLE PPO SMOKE TRAINING")
    print("=" * 72)

    print(
        "Training puzzles:",
        len(train_env.records),
    )

    print(
        "Candidates per puzzle:",
        train_env.top_k,
    )

    print(
        "Observation dimension:",
        train_env.observation_space.shape[0],
    )

    print(
        "Number of actions:",
        train_env.action_space.n,
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={
            "net_arch": {
                "pi": [128, 128],
                "vf": [128, 128],
            }
        },
        verbose=1,
        seed=42,
        device="cpu",
    )

    model.learn(
        total_timesteps=10000,
        progress_bar=False,
    )

    output_path = (
        MODEL_DIR
        / "rollback_ppo_smoke_utility_v1"
    )

    model.save(output_path)

    print()
    print(
        "Saved smoke model:",
        str(output_path) + ".zip",
    )

    evaluate_policy(
        model=model,
        number_of_episodes=20,
    )


if __name__ == "__main__":
    main()
