import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

from gym_wrapper import CutPuzzleGymEnv


def main():
    env = CutPuzzleGymEnv(
        puzzle_dir="data/ppo_puzzles/puzzle_001",
        top_k=66,
        max_steps=80,
        seed=42,
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
    )

    model.learn(
        total_timesteps=20000,
        use_masking=True,
    )

    Path("models").mkdir(exist_ok=True)
    model.save("models/maskable_ppo_cut_puzzle")

    print("Saved model: models/maskable_ppo_cut_puzzle.zip")


if __name__ == "__main__":
    main()