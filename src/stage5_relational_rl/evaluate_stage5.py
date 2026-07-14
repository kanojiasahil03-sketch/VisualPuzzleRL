"""
Stage 5 Evaluation Script.

Loads a trained MaskablePPO model and evaluates on the relational puzzle env.
Reports accuracy, solve rate, and prints assembly traces.

Usage:
    python evaluate_stage5.py --model logs_stage5/2x2_run/final_model --grid 2 --episodes 100
    python evaluate_stage5.py --model logs_stage5/2x2_run/final_model --grid 2 --trace
"""

import argparse
import numpy as np

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from env.relational_puzzle_env import RelationalPuzzleEnv
from env.puzzle_generator import SIDE_NAMES


def mask_fn(env):
    return env.action_masks()


def evaluate(model_path, grid_rows, grid_cols, n_episodes, show_trace, seed):
    env = RelationalPuzzleEnv(
        grid_rows=grid_rows, grid_cols=grid_cols,
        seed=seed, new_puzzle_each_reset=True,
    )
    env = ActionMasker(env, mask_fn)

    model = MaskablePPO.load(model_path)

    accuracies = []
    total_correct = 0
    total_pieces = 0
    perfect_count = 0

    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        ep_actions = []

        if show_trace and ep < 5:
            print(f"\n{'='*50}")
            print(f"Episode {ep + 1}")
            print(f"{'='*50}")
            env.envs[0].render() if hasattr(env, 'envs') else None

        while not done:
            mask = env.action_masks() if hasattr(env, 'action_masks') else None
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc

            # Decode action for trace
            if show_trace and ep < 5:
                act_info = info.get("action", info.get("a", {}))
                if isinstance(act_info, dict):
                    print(f"  → piece {act_info.get('piece','?')} "
                          f"→ anchor {act_info.get('anchor','?')} "
                          f"side {act_info.get('side','?')} "
                          f"rot {act_info.get('rotation','?')}° "
                          f"| reward={reward:.2f} "
                          f"correct={info.get('is_correct', '?')}")

        acc = info.get("final_accuracy", 0.0)
        accuracies.append(acc)
        n_correct = info.get("num_correct", 0)
        total_correct += n_correct
        total_pieces += grid_rows * grid_cols
        if acc == 1.0:
            perfect_count += 1

        if show_trace and ep < 5:
            print(f"  Final accuracy: {acc:.3f}")

    # Summary
    print(f"\n{'='*50}")
    print(f"EVALUATION SUMMARY — {grid_rows}×{grid_cols} puzzle")
    print(f"{'='*50}")
    print(f"  Episodes:           {n_episodes}")
    print(f"  Mean accuracy:      {np.mean(accuracies):.4f}")
    print(f"  Std accuracy:       {np.std(accuracies):.4f}")
    print(f"  Perfect solve rate: {perfect_count}/{n_episodes} "
          f"({perfect_count/n_episodes:.3f})")
    print(f"  Piece-level acc:    {total_correct}/{total_pieces} "
          f"({total_correct/total_pieces:.3f})")
    print(f"  Min accuracy:       {np.min(accuracies):.4f}")
    print(f"  Max accuracy:       {np.max(accuracies):.4f}")

    return accuracies


def main():
    parser = argparse.ArgumentParser(description="Evaluate Stage 5 model")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to saved model (without .zip)")
    parser.add_argument("--grid", type=int, default=2)
    parser.add_argument("--grid_rows", type=int, default=None)
    parser.add_argument("--grid_cols", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--trace", action="store_true",
                        help="Show first 5 episode traces")
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()

    rows = args.grid_rows or args.grid
    cols = args.grid_cols or args.grid

    evaluate(args.model, rows, cols, args.episodes, args.trace, args.seed)


if __name__ == "__main__":
    main()
