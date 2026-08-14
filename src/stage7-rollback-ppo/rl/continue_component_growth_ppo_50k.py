from __future__ import annotations

import sys
from pathlib import Path

from sb3_contrib import MaskablePPO


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "rl"

if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from cached_component_growth_env import CachedComponentGrowthEnv


def main():
    env = CachedComponentGrowthEnv(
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

    model_path = (
        ROOT
        / "models"
        / "component_growth_ppo_smoke_v1.zip"
    )

    model = MaskablePPO.load(
        model_path,
        env=env,
        device="cpu",
    )

    print("=" * 72)
    print("CONTINUING COMPONENT-GROWTH PPO")
    print("=" * 72)
    print("Starting checkpoint:", model_path)
    print("Existing timesteps:", model.num_timesteps)
    print()

    # Current model is ~10,240 steps.
    # Add four equal blocks:
    #
    # 20,480
    # 30,720
    # 40,960
    # 51,200
    block_steps = 10_240

    targets = [
        20_480,
        30_720,
        40_960,
        51_200,
    ]

    for target in targets:
        print()
        print("-" * 72)
        print(
            f"Training from {model.num_timesteps:,} "
            f"toward {target:,} timesteps"
        )
        print("-" * 72)

        model.learn(
            total_timesteps=block_steps,
            reset_num_timesteps=False,
            progress_bar=True,
        )

        output = (
            ROOT
            / "models"
            / f"component_growth_ppo_{target}_steps"
        )

        model.save(str(output))

        print()
        print(
            f"Saved checkpoint: {output}.zip"
        )
        print(
            f"Actual model timesteps: "
            f"{model.num_timesteps:,}"
        )

    print()
    print("=" * 72)
    print("TRAINING COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
