import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO
from multi_puzzle_env import MultiPuzzleGymEnv


env = MultiPuzzleGymEnv(
    dataset_dir="data/ppo_puzzles/test",
    top_k=66,
    max_steps=90,
    seed=123,
)

model = MaskablePPO.load("models/ppo_graph_features_300k")

obs, info = env.reset()

print("Puzzle:", info["puzzle_dir"])
print("Obs shape:", obs.shape)

for step in range(15):
    mask = env.action_masks()

    greedy_action = [i for i, valid in enumerate(mask) if valid][0]

    ppo_action, _ = model.predict(
        obs,
        deterministic=True,
        action_masks=mask,
    )

    ppo_action = int(ppo_action)

    print(
        f"step={step+1}, "
        f"greedy={greedy_action}, "
        f"ppo={ppo_action}, "
        f"same={greedy_action == ppo_action}"
    )

    obs, reward, terminated, truncated, info = env.step(ppo_action)

    print(
        f"    ppo_action true={info.get('is_true')}, "
        f"reward={reward:.3f}, "
        f"wrong_count={info.get('wrong_count')}"
    )

    if terminated or truncated:
        break