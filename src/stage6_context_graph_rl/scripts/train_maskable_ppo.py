import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor

from env.irregular_gym_env import IrregularPuzzleGymEnv


def make_env(seed=42):
    env = IrregularPuzzleGymEnv(
        num_pieces=8,
        top_k=10,
        max_steps=20,
        seed=seed
    )
    env = Monitor(env)
    return env


def main():
    train_env = make_env(seed=42)

    model = MaskablePPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        gamma=0.99,
        verbose=1,
        tensorboard_log=str(ROOT / "logs" / "maskable_ppo")
    )

    print("Training Maskable PPO...")
    model.learn(total_timesteps=20_000)

    save_path = ROOT / "results" / "maskable_ppo_irregular_synthetic"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model.save(str(save_path))
    print(f"Saved model to: {save_path}.zip")


if __name__ == "__main__":
    main()