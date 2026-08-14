from __future__ import annotations

import sys
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl"))

from cached_component_growth_env import CachedComponentGrowthEnv


def main():

    env = CachedComponentGrowthEnv(
        candidate_cache_path=(
            ROOT / "data/spatial_candidate_cache/train_top50.json"
        ),
        anchor_cache_path=(
            ROOT / "data/corner_anchor_cache/train_anchors.json"
        ),
        mode="random",
        seed=42,
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,

        # ONLY experimental change:
        learning_rate=1e-4,

        n_steps=512,
        batch_size=128,
        n_epochs=10,

        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.20,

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

        tensorboard_log=str(
            ROOT / "logs/component_growth_ppo_lr1e4"
        ),

        seed=42,
        device="cpu",
        verbose=1,
    )

    print("=" * 72)
    print("EXPERIMENT A — LEARNING RATE 1e-4")
    print("=" * 72)

    block_steps = 10_240

    targets = [
        10_240,
        20_480,
        30_720,
        40_960,
        51_200,
    ]

    for target in targets:

        print()
        print(f"Training toward {target:,} steps")

        model.learn(
            total_timesteps=block_steps,
            reset_num_timesteps=False,
            progress_bar=True,
        )

        output = (
            ROOT
            / "models"
            / f"component_growth_ppo_lr1e4_{target}_steps"
        )

        model.save(str(output))

        print(
            f"Saved: {output}.zip"
        )

        print(
            f"Actual timesteps: {model.num_timesteps:,}"
        )

    print()
    print("Experiment A complete.")


if __name__ == "__main__":
    main()
