import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO

# from multi_puzzle_env_combined import MultiPuzzleGymEnv
from multi_puzzle_env_combined_flat_reward import MultiPuzzleGymEnv


def evaluate(num_episodes=50):
    env = MultiPuzzleGymEnv(
        dataset_dir="data/ppo_puzzles/test",
        top_k=66,
        max_steps=90,
        seed=123,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox.pt",
    )

    # model = MaskablePPO.load("models/ppo_combined_no_bbox_300k")
    # model = MaskablePPO.load("models/ppo_combined_sorted_300k")
    model = MaskablePPO.load("models/ppo_combined_sorted_flat_reward_300k")

    solved = 0
    total_reward = 0.0
    total_steps = 0
    total_correct = 0
    total_wrong = 0

    for ep in range(num_episodes):
        obs, info = env.reset()

        done = False
        ep_reward = 0.0
        ep_steps = 0
        ep_correct = 0
        ep_wrong = 0
        last_info = info

        while not done:
            action_masks = env.action_masks()

            action, _ = model.predict(
                obs,
                deterministic=True,
                action_masks=action_masks,
            )

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ep_reward += reward
            ep_steps += 1
            last_info = info

            if info.get("is_true"):
                ep_correct += 1
            else:
                ep_wrong += 1

        if last_info.get("solved"):
            solved += 1

        total_reward += ep_reward
        total_steps += ep_steps
        total_correct += ep_correct
        total_wrong += ep_wrong

        print(
            f"Episode {ep + 1}: "
            f"puzzle={Path(last_info.get('puzzle_dir')).name}, "
            f"solved={last_info.get('solved')}, "
            f"steps={ep_steps}, "
            f"correct={ep_correct}, "
            f"wrong={ep_wrong}, "
            f"reward={ep_reward:.3f}"
        )

    print("\n===== Multi-Puzzle PPO Test Summary =====")
    print("Episodes:", num_episodes)
    print("Solved:", solved, "/", num_episodes)
    print("Solved rate:", solved / num_episodes)
    print("Avg reward:", total_reward / num_episodes)
    print("Avg steps:", total_steps / num_episodes)
    print("Avg correct:", total_correct / num_episodes)
    print("Avg wrong:", total_wrong / num_episodes)


if __name__ == "__main__":
    evaluate(num_episodes=50)
