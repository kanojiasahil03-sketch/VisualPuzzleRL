import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_puzzle_env import MultiPuzzleGymEnv


env = MultiPuzzleGymEnv(
    dataset_dir="data/ppo_puzzles/train",
    top_k=66,
    max_steps=90,
    seed=42,
)

for i in range(5):
    obs, info = env.reset()

    print("\nEpisode", i + 1)
    print("Puzzle:", info["puzzle_dir"])
    print("Observation shape:", obs.shape)
    print("Valid actions:", env.action_masks().sum())

    done = False
    steps = 0

    while not done and steps < 3:
        mask = env.action_masks()
        valid_actions = [j for j, valid in enumerate(mask) if valid]
        action = valid_actions[0]

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1

        print(
            f"  step={steps}, action={action}, "
            f"true={info.get('is_true')}, "
            f"reward={reward:.3f}"
        )