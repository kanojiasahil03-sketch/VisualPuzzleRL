import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO

from multi_puzzle_env import MultiPuzzleGymEnv


def run_episode(env, model=None, mode="ppo"):
    obs, info = env.reset()

    done = False
    ep_reward = 0.0
    ep_steps = 0
    ep_correct = 0
    ep_wrong = 0
    last_info = info

    while not done:
        mask = env.action_masks()

        if mode == "greedy":
            valid_actions = [i for i, valid in enumerate(mask) if valid]
            if not valid_actions:
                break
            action = valid_actions[0]

        elif mode == "ppo":
            action, _ = model.predict(
                obs,
                deterministic=True,
                action_masks=mask,
            )

        else:
            raise ValueError(f"Unknown mode: {mode}")

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        ep_reward += reward
        ep_steps += 1
        last_info = info

        if info.get("is_true"):
            ep_correct += 1
        else:
            ep_wrong += 1

    return {
        "puzzle": Path(last_info.get("puzzle_dir")).name,
        "solved": bool(last_info.get("solved")),
        "reward": ep_reward,
        "steps": ep_steps,
        "correct": ep_correct,
        "wrong": ep_wrong,
    }


def evaluate(mode, num_episodes=50):
    env = MultiPuzzleGymEnv(
        dataset_dir="data/ppo_puzzles/test",
        top_k=66,
        max_steps=90,
        seed=123,
    )

    model = None
    if mode == "ppo":
        model = MaskablePPO.load("models/ppo_graph_features_300k")

    results = []

    for ep in range(num_episodes):
        result = run_episode(env, model=model, mode=mode)
        results.append(result)

        print(
            f"{mode.upper()} Episode {ep + 1}: "
            f"puzzle={result['puzzle']}, "
            f"solved={result['solved']}, "
            f"steps={result['steps']}, "
            f"correct={result['correct']}, "
            f"wrong={result['wrong']}, "
            f"reward={result['reward']:.3f}"
        )

    solved = sum(r["solved"] for r in results)
    avg_reward = sum(r["reward"] for r in results) / num_episodes
    avg_steps = sum(r["steps"] for r in results) / num_episodes
    avg_correct = sum(r["correct"] for r in results) / num_episodes
    avg_wrong = sum(r["wrong"] for r in results) / num_episodes

    return {
        "mode": mode,
        "episodes": num_episodes,
        "solved": solved,
        "solved_rate": solved / num_episodes,
        "avg_reward": avg_reward,
        "avg_steps": avg_steps,
        "avg_correct": avg_correct,
        "avg_wrong": avg_wrong,
    }


def main():
    num_episodes = 50

    print("\n===== GREEDY BASELINE =====")
    greedy = evaluate("greedy", num_episodes=num_episodes)

    print("\n===== PPO POLICY =====")
    ppo = evaluate("ppo", num_episodes=num_episodes)

    print("\n===== FINAL COMPARISON =====")
    for r in [greedy, ppo]:
        print(
            f"{r['mode'].upper()}: "
            f"solved_rate={r['solved_rate']:.3f}, "
            f"avg_reward={r['avg_reward']:.3f}, "
            f"avg_steps={r['avg_steps']:.2f}, "
            f"avg_correct={r['avg_correct']:.2f}, "
            f"avg_wrong={r['avg_wrong']:.2f}"
        )


if __name__ == "__main__":
    main()