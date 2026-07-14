import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.irregular_gym_env import IrregularPuzzleGymEnv


env = IrregularPuzzleGymEnv(
    num_pieces=8,
    top_k=10,
    max_steps=20,
    seed=42
)

obs, info = env.reset()

print("Observation shape:", obs.shape)
print("Action space:", env.action_space)
print("Observation space:", env.observation_space)
print("Action mask:", env.action_masks())

done = False
total_reward = 0.0
step = 0

while not done:
    mask = env.action_masks()
    valid_actions = [i for i, valid in enumerate(mask) if valid]

    if not valid_actions:
        print("No valid actions.")
        break

    action = valid_actions[0]

    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    total_reward += reward
    step += 1

    print(
        f"Step {step}: action={action}, "
        f"reward={reward:.3f}, done={done}, "
        f"mask={env.action_masks()}"
    )

print("Total reward:", total_reward)
env.render()