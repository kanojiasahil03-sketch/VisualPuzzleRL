import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from puzzle_env import CutPuzzleEnv


env = CutPuzzleEnv(
    puzzle_dir="data/ppo_puzzles/puzzle_001",
    top_k=66,
    max_steps=80,
    seed=42,
)

obs = env.reset()

print("Observation shape:", obs.shape)
print("Pieces:", env.num_pieces)
print("True edges:", len(env.true_edges))
print("Initial valid actions:", env.get_action_mask().sum())

done = False
total_reward = 0.0
step = 0
correct = 0
wrong = 0

while not done:
    mask = env.get_action_mask()
    valid_actions = [i for i, valid in enumerate(mask) if valid]

    if not valid_actions:
        print("No valid actions left.")
        break

    action = valid_actions[0]

    obs, reward, done, info = env.step(action)
    total_reward += reward
    step += 1

    if info.get("is_true"):
        correct += 1
    else:
        wrong += 1

    print(
        f"Step {step}: action={action}, "
        f"candidate={info.get('candidate_id')}, "
        f"{info.get('piece_a')}-{info.get('piece_b')}, "
        f"true={info.get('is_true')}, "
        f"valid={info.get('valid')}, "
        f"score={info.get('score'):.3f}, "
        f"correct={info.get('correct_edges')}/{info.get('total_true_edges')}, "
        f"reward={reward:.3f}, "
        f"done={done}"
    )

print("\nTotal reward:", total_reward)
print("Correct actions:", correct)
print("Wrong actions:", wrong)