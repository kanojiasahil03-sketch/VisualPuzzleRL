import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.irregular_env import IrregularPuzzleEnv


env = IrregularPuzzleEnv(
    num_pieces=8,
    top_k=10,
    max_steps=20,
    seed=42
)

obs = env.reset()

print("Observation shape:", obs.shape)
print("Action mask:", env.get_action_mask())
print("True edges:", env.true_edges)

done = False
total_reward = 0.0
step = 0

while not done:
    mask = env.get_action_mask()

    # Simple greedy baseline:
    # choose highest-score valid candidate
    valid_actions = [i for i, valid in enumerate(mask) if valid]

    if not valid_actions:
        print("No valid actions left.")
        break

    action = valid_actions[0]

    obs, reward, done, info = env.step(action)

    total_reward += reward
    step += 1

    print(
        f"Step {step}: "
        f"action={action}, "
        f"candidate={info['candidate_id']}, "
        f"{info['piece_a']}-{info['piece_b']}, "
        f"true={info['is_true']}, "
        f"valid={info['valid']}, "
        f"score={info['score']:.3f}, "
        f"reward={reward:.3f}, "
        f"done={done}"
    )

print("\nTotal reward:", total_reward)
env.graph.summary()
print("Final graph features:", env.graph.graph_features())