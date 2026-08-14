from __future__ import annotations

import sys
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "rl"

if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from cached_component_growth_env import CachedComponentGrowthEnv


def main() -> None:
    train_env = CachedComponentGrowthEnv(
        candidate_cache_path=(
            ROOT
            / "data"
            / "spatial_candidate_cache"
            / "train_top50.json"
        ),
        anchor_cache_path=(
            ROOT
            / "data"
            / "corner_anchor_cache"
            / "train_anchors.json"
        ),
        mode="random",
        seed=42,
    )

    model_dir = ROOT / "models"
    log_dir = ROOT / "logs" / "component_growth_ppo"

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=train_env,

        # Fresh PPO training.
        learning_rate=3e-4,

        n_steps=512,
        batch_size=128,
        n_epochs=10,

        gamma=0.99,
        gae_lambda=0.95,

        clip_range=0.2,

        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,

        policy_kwargs={
            "activation_fn": torch.nn.ReLU,
            "net_arch": {
                "pi": [256, 128],
                "vf": [256, 128],
            },
        },

        tensorboard_log=str(log_dir),

        seed=42,
        device="cpu",
        verbose=1,
    )

    print()
    print("=" * 70)
    print("FRESH COMPONENT-GROWTH PPO")
    print("=" * 70)

    print(
        "Training puzzles:",
        len(train_env.puzzle_indices),
    )

    print(
        "Observation dimension:",
        train_env.observation_space.shape,
    )

    print(
        "Action space:",
        train_env.action_space,
    )

    print()
    print("Policy:")
    print(model.policy)
    print()

    model.learn(
        total_timesteps=10_000,
        progress_bar=True,
    )

    output_path = (
        model_dir
        / "component_growth_ppo_smoke_v1"
    )

    model.save(
        str(output_path)
    )

    print()
    print(
        "Saved:",
        str(output_path) + ".zip",
    )


if __name__ == "__main__":
    main()
