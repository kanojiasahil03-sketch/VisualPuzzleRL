import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO

from multi_puzzle_env import MultiPuzzleGymEnv


def main():
    env = MultiPuzzleGymEnv(
        dataset_dir="data/ppo_puzzles/train",
        top_k=66,
        max_steps=90,
        seed=42,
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
    model.save("models/ppo_classifier_feature_300k")
    print("Saved model: models/ppo_classifier_feature_300k.zip")

if __name__ == "__main__":
    main()