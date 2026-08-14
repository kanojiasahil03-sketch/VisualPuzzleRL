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
        candidate_cache_path=(ROOT / "data/spatial_candidate_cache/train_top50.json"),
        anchor_cache_path=(ROOT / "data/corner_anchor_cache/train_anchors.json"),
        mode="random",
        seed=42,
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=128,
        # Experiment B: only this changed
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.20,
        ent_coef=0.001,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={
            "activation_fn": torch.nn.ReLU,
            "net_arch": {
                "pi": [256, 128],
                "vf": [256, 128],
            },
        },
        tensorboard_log=str(ROOT / "logs/component_growth_ppo_epochs5"),
        seed=42,
        device="cpu",
        verbose=1,
    )

    block_steps = 10_240

    targets = [
        10_240,
        20_480,
        30_720,
        40_960,
        51_200,
        61_440,
        71_680,
        81_920,
        92_160,
        102_400,
    ]

    print("=" * 72)
    print("EXPERIMENT B — n_epochs = 5")
    print("=" * 72)

    for target in targets:

        print()
        print(f"Training toward {target:,} steps")

        model.learn(
            total_timesteps=block_steps,
            reset_num_timesteps=False,
            progress_bar=True,
        )

        output = ROOT / "models" / f"component_growth_ppo_epochs5_{target}_steps"

        model.save(str(output))

        print(f"Saved: {output}.zip")
        print(f"Actual timesteps: {model.num_timesteps:,}")

    print()
    print("Experiment B complete.")


if __name__ == "__main__":
    main()
