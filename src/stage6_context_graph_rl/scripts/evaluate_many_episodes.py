import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO
from irregular_gym_env import IrregularPuzzleGymEnv


MODEL_PATH = ROOT / "results" / "maskable_ppo_irregular_synthetic.zip"


def run_episode(model, seed):
    env = IrregularPuzzleGymEnv(
        num_pieces=8,
        top_k=10,
        max_steps=20,
        seed=seed
    )

    obs, info = env.reset()

    done = False
    total_reward = 0.0
    correct = 0
    wrong = 0
    steps = 0
    solved = False

    while not done:
        action_masks = env.action_masks()

        action, _ = model.predict(
            obs,
            deterministic=True,
            action_masks=action_masks
        )

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        total_reward += reward
        steps += 1

        if info.get("is_true", False):
            correct += 1
        else:
            wrong += 1

        solved = info.get("solved", False)

    return total_reward, correct, wrong, steps, solved


def main():
    model = MaskablePPO.load(str(MODEL_PATH))

    episodes = 100

    rewards = []
    correct_list = []
    wrong_list = []
    steps_list = []
    solved_list = []

    for seed in range(episodes):
        reward, correct, wrong, steps, solved = run_episode(model, seed)
        rewards.append(reward)
        correct_list.append(correct)
        wrong_list.append(wrong)
        steps_list.append(steps)
        solved_list.append(solved)

    print("Evaluation over", episodes, "episodes")
    print("Average reward:", sum(rewards) / episodes)
    print("Average correct actions:", sum(correct_list) / episodes)
    print("Average wrong actions:", sum(wrong_list) / episodes)
    print("Average steps:", sum(steps_list) / episodes)
    print("Solved rate:", sum(solved_list) / episodes)


if __name__ == "__main__":
    main()