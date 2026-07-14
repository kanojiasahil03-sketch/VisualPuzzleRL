"""
Stage 5 Irregular Training Script.

Same MaskablePPO approach but for irregular scissor-cut pieces
with variable edge counts.

Usage:
    python train_irregular.py --pieces 9 --steps 1000000 --tag irr_9p_run1
    python train_irregular.py --pieces 16 --steps 2000000 --tag irr_16p_run1
"""

import argparse
import os
import time
import numpy as np

from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from env.irregular_puzzle_env import IrregularPuzzleEnv


def mask_fn(env: IrregularPuzzleEnv) -> np.ndarray:
    return env.action_masks()


class IrregularMetricsCallback(BaseCallback):
    """Log irregular puzzle metrics during training."""

    def __init__(self, eval_freq: int = 5000, verbose: int = 1):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.episode_accuracies = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "final_accuracy" in info:
                self.episode_accuracies.append(info["final_accuracy"])

        if self.num_timesteps % self.eval_freq == 0 and self.episode_accuracies:
            recent = self.episode_accuracies[-100:]
            mean_acc = np.mean(recent)
            perfect = sum(1 for a in recent if a >= 0.99) / len(recent)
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


def make_env(num_pieces, seed=None):
    env = IrregularPuzzleEnv(
        num_pieces=num_pieces,
        seed=seed,
        new_puzzle_each_reset=True,
    )
    env = ActionMasker(env, mask_fn)
    env = Monitor(env)
    return env


def main():
    parser = argparse.ArgumentParser(description="Train Stage 5 Irregular RL")
    parser.add_argument("--pieces", type=int, default=9,
                        help="Number of puzzle pieces")
    parser.add_argument("--steps", type=int, default=1_000_000,
                        help="Total training timesteps")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_steps", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--log_dir", type=str, default="logs_stage5")
    args = parser.parse_args()

    tag = args.tag or f"irr_{args.pieces}p_{int(time.time())}"
    run_dir = os.path.join(args.log_dir, tag)
    os.makedirs(run_dir, exist_ok=True)

    print("=" * 60)
    print(f"Stage 5 IRREGULAR RL — {args.pieces} pieces")
    print(f"  Log dir: {run_dir}")
    print(f"  Steps:   {args.steps:,}")
    print("=" * 60)

    train_env = make_env(args.pieces, seed=args.seed)

    # Print env info
    inner = train_env.unwrapped if hasattr(train_env, 'unwrapped') else train_env
    while hasattr(inner, 'env'):
        inner = inner.env
    if hasattr(inner, 'max_edges'):
        print(f"  Max edges:  {inner.max_edges}")
        print(f"  Actions:    {inner.total_actions}")
        print(f"  Obs size:   {inner.obs_size}")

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
        ent_coef=0.05,
        verbose=1,
        seed=args.seed,
        tensorboard_log=run_dir,
    )

    print(f"\nPolicy: {model.policy.__class__.__name__}")
    print(f"Network: {sum(p.numel() for p in model.policy.parameters())} params\n")

    metrics_cb = IrregularMetricsCallback(eval_freq=5000, verbose=1)

    print("Training started...")
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=metrics_cb, progress_bar=True)
    elapsed = time.time() - t0
    print(f"\nTraining complete in {elapsed:.1f}s ({elapsed / 60:.1f}min)")

    final_path = os.path.join(run_dir, "final_model")
    model.save(final_path)
    print(f"Model saved to {final_path}")

    # Quick eval
    print("\n--- Final Evaluation (50 episodes) ---")
    eval_env = make_env(args.pieces, seed=args.seed + 1000)
    accuracies = []
    for ep in range(50):
        obs, _ = eval_env.reset()
        done = False
        while not done:
            mask = eval_env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            obs, reward, term, trunc, info = eval_env.step(action)
            done = term or trunc
        if "final_accuracy" in info:
            accuracies.append(info["final_accuracy"])

    if accuracies:
        print(f"  Mean accuracy:      {np.mean(accuracies):.3f}")
        print(f"  Perfect solve rate: {sum(1 for a in accuracies if a >= 0.99) / len(accuracies):.3f}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
