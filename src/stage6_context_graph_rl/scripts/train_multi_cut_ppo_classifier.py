#!/usr/bin/env python3
"""
Train MaskablePPO using learned classifier probabilities.

This script:
  1. Loads the trained edge classifier
  2. Wraps MultiPuzzleGymEnv to inject learned_probability into observations
  3. Trains MaskablePPO with F1-based terminal reward
  4. Saves the model

Usage:
    cd ~/puzzle_rl/src/stage6_context_graph_rl
    python3 scripts/train_multi_cut_ppo_classifier.py
    python3 scripts/train_multi_cut_ppo_classifier.py --steps 500000 --tag classifier_graph
"""

import sys
import argparse
import time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from edge_classifier import EdgeClassifier, extract_candidate_features
from multi_puzzle_env import MultiPuzzleGymEnv


class ClassifierEnvWrapper(gym.Env):
    """
    Wraps MultiPuzzleGymEnv to:
      1. Replace final_score with learned P(true edge) in observations
      2. Add graph-context features
      3. Use F1-based terminal reward

    The wrapper intercepts observations and augments candidate features
    with classifier probabilities while keeping graph features intact.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, base_env: MultiPuzzleGymEnv, classifier: EdgeClassifier):
        super().__init__()
        self.env = base_env
        self.classifier = classifier

        # Get base env dimensions
        base_obs = base_env.observation_space
        base_act = base_env.action_space

        # We augment the observation with:
        # +1 for learned_probability per candidate in current obs
        # Keep action space the same
        self.action_space = base_act

        # Compute augmented obs size
        # Base obs + 1 (learned_prob for current candidate)
        base_size = base_obs.shape[0] if hasattr(base_obs, 'shape') else base_obs.n
        self.aug_size = 1  # learned_probability
        total_size = base_size + self.aug_size

        self.observation_space = spaces.Box(
            low=-1.0, high=2.0,
            shape=(total_size,),
            dtype=np.float32,
        )

        # Track state for F1 reward
        self._correct_count = 0
        self._wrong_count = 0
        self._total_true_edges = 0

    def _augment_obs(self, obs: np.ndarray) -> np.ndarray:
        """Add learned probability to observation."""
        # Get current candidate features from the inner env
        inner = self.env
        # Navigate wrapper layers to reach the actual puzzle env
        actual_env = inner
        while hasattr(actual_env, 'env'):
            actual_env = actual_env.env
        if hasattr(actual_env, 'unwrapped'):
            actual_env = actual_env.unwrapped

        learned_prob = 0.5  # default

        # Try to get current candidates and compute probability
        if hasattr(actual_env, 'candidates') and hasattr(actual_env, 'current_candidate_idx'):
            idx = getattr(actual_env, 'current_candidate_idx', 0)
            candidates = actual_env.candidates
            if candidates and 0 <= idx < len(candidates):
                feat = extract_candidate_features(candidates[idx])
                learned_prob = self.classifier.predict_proba_single(feat)
        elif hasattr(actual_env, 'candidates') and actual_env.candidates:
            # Compute for all candidates, use mean or best
            all_feats = np.array([
                extract_candidate_features(c) for c in actual_env.candidates
            ], dtype=np.float32)
            all_probs = self.classifier.predict_proba_numpy(all_feats)
            learned_prob = float(all_probs.max()) if len(all_probs) > 0 else 0.5

        aug = np.array([learned_prob], dtype=np.float32)
        return np.concatenate([obs, aug])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._correct_count = 0
        self._wrong_count = 0

        # Get total true edges for F1 calculation
        actual_env = self.env
        while hasattr(actual_env, 'env'):
            actual_env = actual_env.env
        if hasattr(actual_env, 'unwrapped'):
            actual_env = actual_env.unwrapped
        self._total_true_edges = getattr(actual_env, 'num_true_edges',
                                         getattr(actual_env, 'n_true_edges', 25))

        return self._augment_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Track correct/wrong for F1
        if info.get('is_correct', False):
            self._correct_count += 1
        elif info.get('valid', True) and not info.get('is_correct', True):
            self._wrong_count += 1

        # Override terminal reward with F1-based
        if terminated or truncated:
            precision = self._correct_count / max(self._correct_count + self._wrong_count, 1)
            recall = self._correct_count / max(self._total_true_edges, 1)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            # Add F1 bonus (on top of existing step rewards)
            reward += 5.0 * f1

        return self._augment_obs(obs), reward, terminated, truncated, info

    def action_masks(self):
        if hasattr(self.env, 'action_masks'):
            return self.env.action_masks()
        actual = self.env
        while hasattr(actual, 'env'):
            actual = actual.env
        if hasattr(actual, 'action_masks'):
            return actual.action_masks()
        # Fallback
        return np.ones(self.action_space.n, dtype=bool)

    def render(self):
        return self.env.render()


def mask_fn(env):
    return env.action_masks()


def main():
    parser = argparse.ArgumentParser(description="Train PPO with classifier")
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_steps", type=int, default=512)
    parser.add_argument("--classifier", default="models/edge_classifier.pt")
    parser.add_argument("--data_dir", default="data/ppo_puzzles/train")
    parser.add_argument("--tag", default="classifier_graph")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    classifier_path = ROOT / args.classifier
    data_dir = ROOT / args.data_dir
    save_name = f"ppo_{args.tag}_{args.steps // 1000}k"
    save_path = ROOT / "models" / f"{save_name}.zip"

    print("=" * 60)
    print("PPO Training with Learned Classifier")
    print("=" * 60)
    print(f"Classifier: {classifier_path}")
    print(f"Data:       {data_dir}")
    print(f"Steps:      {args.steps:,}")
    print(f"Save:       {save_path}")
    print()

    # Load classifier
    classifier = EdgeClassifier.load(str(classifier_path))

    # Create base environment
    base_env = MultiPuzzleGymEnv(str(data_dir))

    # Wrap with classifier
    wrapped_env = ClassifierEnvWrapper(base_env, classifier)
    wrapped_env = ActionMasker(wrapped_env, mask_fn)
    wrapped_env = Monitor(wrapped_env)

    print(f"Obs space: {wrapped_env.observation_space}")
    print(f"Act space: {wrapped_env.action_space}")
    print()

    # Create model
    model = MaskablePPO(
        "MlpPolicy",
        wrapped_env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,
        verbose=1,
        seed=args.seed,
    )

    print(f"Policy params: {sum(p.numel() for p in model.policy.parameters()):,}")
    print()

    # Train
    t0 = time.time()
    model.learn(total_timesteps=args.steps, progress_bar=True)
    elapsed = time.time() - t0
    print(f"\nTraining complete in {elapsed:.0f}s ({elapsed/60:.1f}min)")

    # Save
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    print(f"Model saved to {save_path}")

    wrapped_env.close()


if __name__ == "__main__":
    main()
