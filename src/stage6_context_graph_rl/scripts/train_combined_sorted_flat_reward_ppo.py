import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO

# from multi_puzzle_env_combined import MultiPuzzleGymEnv
from multi_puzzle_env_combined_flat_reward import MultiPuzzleGymEnv


def main():
    env = MultiPuzzleGymEnv(
        dataset_dir="data/ppo_puzzles/train",
        top_k=66,
        max_steps=90,
        seed=42,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox.pt",
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
    )

    model.learn(
        total_timesteps=300000,
        use_masking=True,
    )

    Path("models").mkdir(exist_ok=True)

    # save_path = "models/ppo_combined_sorted_300k"
    # save_path = "models/ppo_combined_sorted_smoke"
    save_path = "models/ppo_combined_sorted_flat_reward_300k"
    
    # save_path="models/ppo_combined_sorted_flat_reward_smoke"
    model.save(save_path)

    print(f"Saved model: {save_path}.zip")


if __name__ == "__main__":
    main()
