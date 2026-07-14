"""
Stage 5 Training Script — Relational Graph-RL Puzzle Assembly.

Uses MaskablePPO (sb3-contrib) with the RelationalPuzzleEnv.
Action masking ensures the agent only considers valid
(piece, anchor, side, rotation) tuples.

Usage:
    python train_stage5.py --grid 2 --steps 200000
    python train_stage5.py --grid 3 --steps 1000000 --tag 3x3_run1
"""

import argparse
import os
import sys
import time
import numpy as np

from stable_baselines3.common.callbacks import (
    BaseCallback, EvalCallback, CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from env.relational_puzzle_env import RelationalPuzzleEnv


# ------------------------------------------------------------------
# Action mask function (required by sb3-contrib ActionMasker wrapper)
# ------------------------------------------------------------------

def mask_fn(env: RelationalPuzzleEnv) -> np.ndarray:
    return env.action_masks()


# ------------------------------------------------------------------
# Custom logging callback
# ------------------------------------------------------------------

class MetricsCallback(BaseCallback):
    """Log puzzle-specific metrics during training."""

    def __init__(self, eval_freq: int = 5000, n_eval_episodes: int = 20, verbose: int = 1):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.episode_rewards = []
        self.episode_accuracies = []

    def _on_step(self) -> bool:
        # Collect info from completed episodes
        for info in self.locals.get("infos", []):
            if "final_accuracy" in info:
                self.episode_accuracies.append(info["final_accuracy"])

        # Periodic evaluation log
        if self.num_timesteps % self.eval_freq == 0 and self.episode_accuracies:
            recent = self.episode_accuracies[-100:]
            mean_acc = np.mean(recent)
            perfect = sum(1 for a in recent if a == 1.0) / len(recent)
            if self.verbose:
                print(
                    f"  [Step {self.num_timesteps:>8d}]  "
                    f"mean_accuracy={mean_acc:.3f}  "
                    f"perfect_rate={perfect:.3f}  "
                    f"episodes={len(self.episode_accuracies)}"
                )
            self.logger.record("puzzle/mean_accuracy", mean_acc)
            self.logger.record("puzzle/perfect_solve_rate", perfect)
            self.logger.record("puzzle/total_episodes", len(self.episode_accuracies))

        return True


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def make_env(grid_rows, grid_cols, seed=None):
    """Create a wrapped environment."""
    env = RelationalPuzzleEnv(
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        seed=seed,
        new_puzzle_each_reset=True,
    )
    env = ActionMasker(env, mask_fn)
    env = Monitor(env)
    return env


def main():
    parser = argparse.ArgumentParser(description="Train Stage 5 Relational RL")
    parser.add_argument("--grid", type=int, default=2,
                        help="Grid size (e.g. 2 for 2x2, 3 for 3x3)")
    parser.add_argument("--grid_rows", type=int, default=None)
    parser.add_argument("--grid_cols", type=int, default=None)
    parser.add_argument("--steps", type=int, default=200_000,
                        help="Total training timesteps")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_steps", type=int, default=512,
                        help="Rollout buffer size per update")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="",
                        help="Run tag for log/model directory")
    parser.add_argument("--log_dir", type=str, default="logs_stage5")
    args = parser.parse_args()

    rows = args.grid_rows or args.grid
    cols = args.grid_cols or args.grid

    tag = args.tag or f"{rows}x{cols}_{int(time.time())}"
    run_dir = os.path.join(args.log_dir, tag)
    os.makedirs(run_dir, exist_ok=True)

    print("=" * 60)
    print(f"Stage 5 Relational RL — {rows}×{cols} puzzle")
    print(f"  Pieces:      {rows * cols}")
    print(f"  Action space: Discrete({rows*cols * rows*cols * 4 * 4})")
    print(f"  Steps:       {args.steps:,}")
    print(f"  Run dir:     {run_dir}")
    print("=" * 60)

    # Create environments
    train_env = make_env(rows, cols, seed=args.seed)
    eval_env = make_env(rows, cols, seed=args.seed + 1000)

    # Create model
    model = MaskablePPO(
        "MlpPolicy",
        train_env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.05,          # encourage exploration early
        verbose=1,
        seed=args.seed,
        tensorboard_log=run_dir,
    )

    print(f"\nPolicy network:\n{model.policy}\n")

    # Callbacks
    metrics_cb = MetricsCallback(eval_freq=2000, verbose=1)
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(run_dir, "best_model"),
        log_path=os.path.join(run_dir, "eval_logs"),
        eval_freq=5000,
        n_eval_episodes=20,
        deterministic=True,
    )
    callbacks = CallbackList([metrics_cb, eval_cb])

    # Train
    print("Training started...")
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks, progress_bar=True)
    elapsed = time.time() - t0
    print(f"\nTraining complete in {elapsed:.1f}s ({elapsed/60:.1f}min)")

    # Save final model
    final_path = os.path.join(run_dir, "final_model")
    model.save(final_path)
    print(f"Model saved to {final_path}")

    # Quick evaluation
    print("\n--- Final Evaluation (50 episodes) ---")
    accuracies = []
    for ep in range(50):
        obs, _ = eval_env.reset()
        done = False
        while not done:
            mask = eval_env.action_masks() if hasattr(eval_env, 'action_masks') else None
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            obs, reward, term, trunc, info = eval_env.step(action)
            done = term or trunc
        if "final_accuracy" in info:
            accuracies.append(info["final_accuracy"])

    if accuracies:
        print(f"  Mean accuracy:      {np.mean(accuracies):.3f}")
        print(f"  Perfect solve rate: {sum(1 for a in accuracies if a==1.0)/len(accuracies):.3f}")
    else:
        print("  No completed episodes")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
