"""
train_irregular.py
Train PPO on the irregular puzzle environment.
Baseline to beat: confidence-greedy ordering (~75% at 25 pieces, ~70% at 50).
"""
import sys, os, glob
import numpy as np
import cv2 as cv
sys.path.insert(0, os.path.dirname(__file__))

from irregular_generator import IrregularPuzzleGenerator
from irregular_edge_extractor import IrregularEdgeExtractor
from irregular_compatibility import build_compatibility_matrix
from irregular_env import IrregularPuzzleEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

IMG_DIR  = '/home/sahil/puzzle_rl/data/test_images'
SAVE_DIR = '/home/sahil/puzzle_rl/models/stage2_irregular'
os.makedirs(SAVE_DIR, exist_ok=True)

def build_env(img_path, n_pieces, amplitude=12, seed=42, min_area_frac=0.005):
    gen = IrregularPuzzleGenerator(img_path, n_pieces=n_pieces, amplitude=amplitude,
                                    seed=seed, min_area_frac=min_area_frac)
    pieces = gen.generate()
    extractor = IrregularEdgeExtractor(gen)
    descriptors = extractor.extract_all()
    edge_adj = gen.get_edge_adjacency(dist_thresh=10.0)
    matrix, piece_ids = build_compatibility_matrix(descriptors, max_edges=10)
    return IrregularPuzzleEnv(gen, descriptors, matrix, piece_ids, edge_adj)

def make_env_fn(img_path, n_pieces, seed):
    def _init():
        return Monitor(build_env(img_path, n_pieces, seed=seed))
    return _init

def evaluate(model, img_path, n_pieces, n_episodes=10, base_seed=100):
    results = []
    for ep in range(n_episodes):
        env = build_env(img_path, n_pieces, seed=base_seed+ep)
        obs, _ = env.reset(seed=0)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(action))
            done = term or trunc
        total_decisions = info['n_pieces'] - 4  # minus 4 corners
        results.append(info['correct_placed'] / max(total_decisions, 1))
    return np.mean(results) * 100, np.std(results) * 100

def evaluate_baseline(img_path, n_pieces, action, n_episodes=10, base_seed=100):
    results = []
    for ep in range(n_episodes):
        env = build_env(img_path, n_pieces, seed=base_seed+ep)
        obs, _ = env.reset(seed=0)
        done = False
        while not done:
            a = min(action, env.action_space.n - 1)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        total_decisions = info['n_pieces'] - 4
        results.append(info['correct_placed'] / max(total_decisions, 1))
    return np.mean(results) * 100, np.std(results) * 100

images = sorted(glob.glob(f'{IMG_DIR}/*.JPG') + glob.glob(f'{IMG_DIR}/*.jpg'))
print(f"Images: {[os.path.basename(i) for i in images]}")

# Train on 25 pieces, varied seeds for generalisation (each episode = new puzzle instance)
N_PIECES = 25
print(f"\n=== Training PPO on {N_PIECES}-piece irregular puzzles ===")

env_fns = [make_env_fn(images[0], N_PIECES, seed=s) for s in range(8)]
vec_env = VecMonitor(DummyVecEnv(env_fns))

model = PPO('MlpPolicy', vec_env, verbose=1, seed=42,
            learning_rate=3e-4, n_steps=512, batch_size=128,
            n_epochs=10, ent_coef=0.02, clip_range=0.2, gamma=0.99)

model.learn(total_timesteps=300_000, progress_bar=True)
model.save(f'{SAVE_DIR}/ppo_25pieces')

print("\n=== Evaluation (held-out seeds 100-109) ===")
ppo_avg, ppo_std = evaluate(model, images[0], N_PIECES)
print(f"PPO:              {ppo_avg:.1f}% +- {ppo_std:.1f}%")

b0_avg, b0_std = evaluate_baseline(images[0], N_PIECES, action=0)
print(f"Baseline (a=0):   {b0_avg:.1f}% +- {b0_std:.1f}%")

b4_avg, b4_std = evaluate_baseline(images[0], N_PIECES, action=4)
print(f"Baseline (a=4):   {b4_avg:.1f}% +- {b4_std:.1f}%")

print(f"\nDone. Model: {SAVE_DIR}/ppo_25pieces.zip")
