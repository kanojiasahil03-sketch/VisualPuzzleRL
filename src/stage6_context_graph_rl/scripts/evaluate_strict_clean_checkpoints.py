import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO

from multi_puzzle_env_combined_flat_reward import MultiPuzzleGymEnv

MODELS = [
    (
        "100k",
        "models/checkpoints_strict_clean_flat_reward/"
        "ppo_strict_clean_flat_reward_100000_steps.zip",
    ),
    (
        "300k",
        "models/checkpoints_strict_clean_flat_reward/"
        "ppo_strict_clean_flat_reward_300000_steps.zip",
    ),
    (
        "600k",
        "models/checkpoints_strict_clean_flat_reward/"
        "ppo_strict_clean_flat_reward_600000_steps.zip",
    ),
    (
        "1M",
        "models/ppo_strict_clean_flat_reward_1m.zip",
    ),
]


def evaluate_model(model_path):
    env = MultiPuzzleGymEnv(
        dataset_dir="data/ppo_puzzles/test",
        top_k=66,
        max_steps=90,
        seed=123,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path=("models/combined_resnet_no_bbox_strict_clean.pt"),
    )

    model = MaskablePPO.load(model_path)

    solved = 0
    total_reward = 0.0
    total_steps = 0
    total_correct = 0
    total_wrong = 0

    puzzle_dirs = list(env.puzzle_dirs)

    for puzzle_dir in puzzle_dirs:
        env.puzzle_dirs = [puzzle_dir]
        obs, info = env.reset()

        done = False
        episode_reward = 0.0
        episode_steps = 0
        correct = 0
        wrong = 0
        last_info = info

        while not done:
            mask = env.action_masks()

            action, _ = model.predict(
                obs,
                deterministic=True,
                action_masks=mask,
            )

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            episode_reward += reward
            episode_steps += 1
            last_info = info

            if info.get("is_true") is True:
                correct += 1
            elif info.get("is_true") is False:
                wrong += 1

        solved += int(last_info.get("solved", False))
        total_reward += episode_reward
        total_steps += episode_steps
        total_correct += correct
        total_wrong += wrong

    count = len(puzzle_dirs)

    return {
        "solved": solved,
        "count": count,
        "solve_rate": solved / count,
        "avg_reward": total_reward / count,
        "avg_steps": total_steps / count,
        "avg_correct": total_correct / count,
        "avg_wrong": total_wrong / count,
    }


def main():
    for label, model_path in MODELS:
        path = ROOT / model_path

        if not path.exists():
            print(f"{label}: missing model: {path}")
            continue

        result = evaluate_model(str(path))

        print(f"\n===== {label} =====")
        print(
            "Solved:",
            result["solved"],
            "/",
            result["count"],
        )
        print("Solve rate:", result["solve_rate"])
        print("Avg reward:", result["avg_reward"])
        print("Avg steps:", result["avg_steps"])
        print("Avg correct:", result["avg_correct"])
        print("Avg wrong:", result["avg_wrong"])


if __name__ == "__main__":
    main()
