import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_puzzle_env_combined import MultiPuzzleGymEnv


def evaluate():
    env = MultiPuzzleGymEnv(
        dataset_dir="data/ppo_puzzles/test",
        top_k=66,
        max_steps=90,
        seed=123,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",
    )

    solved = 0
    total_reward = 0.0
    total_correct = 0
    total_wrong = 0
    total_steps = 0

    puzzle_dirs = list(env.puzzle_dirs)

    for puzzle_dir in puzzle_dirs:
        # Force evaluation on one unique puzzle.
        env.puzzle_dirs = [puzzle_dir]

        obs, info = env.reset()

        done = False
        episode_reward = 0.0
        correct = 0
        wrong = 0
        steps = 0
        last_info = info

        while not done:
            mask = env.action_masks()
            base_env = env.current_env

            valid_actions = [index for index, is_valid in enumerate(mask) if is_valid]

            if not valid_actions:
                break

            # Greedy diagnostic:
            # choose the currently valid candidate with the
            # highest non-privileged combined probability.
            action = max(
                valid_actions,
                key=lambda index: float(base_env.combined_probabilities[index]),
            )

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            episode_reward += reward
            steps += 1
            last_info = info

            if info.get("is_true") is True:
                correct += 1
            elif info.get("is_true") is False:
                wrong += 1

        is_solved = bool(last_info.get("solved", False))

        solved += int(is_solved)
        total_reward += episode_reward
        total_correct += correct
        total_wrong += wrong
        total_steps += steps

        print(
            f"{puzzle_dir.name}: "
            f"solved={is_solved}, "
            f"steps={steps}, "
            f"correct={correct}, "
            f"wrong={wrong}, "
            f"reward={episode_reward:.3f}"
        )

    count = len(puzzle_dirs)

    print("\n===== Combined Greedy Summary =====")
    print("Unique puzzles:", count)
    print("Solved:", solved, "/", count)
    print("Solved rate:", solved / count)
    print("Avg reward:", total_reward / count)
    print("Avg steps:", total_steps / count)
    print("Avg correct:", total_correct / count)
    print("Avg wrong:", total_wrong / count)


if __name__ == "__main__":
    evaluate()
