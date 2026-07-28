import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CheckpointCallback

from multi_puzzle_env_combined_flat_reward import MultiPuzzleGymEnv


def main():
    env = MultiPuzzleGymEnv(
        dataset_dir="data/ppo_puzzles/train",
        top_k=66,
        max_steps=90,
        seed=42,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path=("models/combined_resnet_no_bbox_strict_clean.pt"),
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.0,
        verbose=1,
    )

    checkpoint_dir = Path("models/checkpoints_strict_clean_flat_reward")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path=str(checkpoint_dir),
        name_prefix="ppo_strict_clean_flat_reward",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    model.learn(
        total_timesteps=1_000_000,
        use_masking=True,
        callback=checkpoint_callback,
    )

    save_path = "models/ppo_strict_clean_flat_reward_1m"
    model.save(save_path)

    print(f"Saved final model: {save_path}.zip")


if __name__ == "__main__":
    main()
