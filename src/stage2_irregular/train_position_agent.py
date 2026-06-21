"""
Train PPO Agent 2 — position/rotation selector.
"""
import sys, os, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from irregular_generator import IrregularPuzzleGenerator
from position_env import PositionEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
import cv2 as cv

IMG_DIR  = '/home/sahil/puzzle_rl/data/test_images'
SAVE_DIR = '/home/sahil/puzzle_rl/models/stage2_irregular'
os.makedirs(SAVE_DIR, exist_ok=True)

images = sorted(glob.glob(f'{IMG_DIR}/*.JPG') + glob.glob(f'{IMG_DIR}/*.jpg') +
                glob.glob(f'{IMG_DIR}/*.jpeg'))
print(f"Training images: {[os.path.basename(i) for i in images]}")

def make_env_fn(img_path, n_pieces, seed):
    def _init():
        gen = IrregularPuzzleGenerator(img_path, n_pieces=n_pieces,
                                        amplitude=12, seed=seed,
                                        min_area_frac=0.005)
        gen.generate()
        ref = cv.imread(img_path)
        ref = cv.resize(ref, (800, int(800 * gen.H / gen.W)))
        return Monitor(PositionEnv(gen, ref))
    return _init

def evaluate(model, img_path, n_pieces, n_ep=15, base_seed=200):
    results = []
    for ep in range(n_ep):
        gen = IrregularPuzzleGenerator(img_path, n_pieces=n_pieces,
                                        amplitude=12, seed=base_seed+ep,
                                        min_area_frac=0.005)
        gen.generate()
        ref = cv.imread(img_path)
        ref = cv.resize(ref, (800, int(800 * gen.H / gen.W)))
        env = PositionEnv(gen, ref)
        obs, _ = env.reset(seed=0)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(action))
            done = term or trunc
        d = max(info['n_pieces']-1, 1)
        results.append(info['correct_placed']/d)
    return np.mean(results)*100, np.std(results)*100

def greedy_baseline(img_path, n_pieces, n_ep=15, base_seed=200):
    results = []
    for ep in range(n_ep):
        gen = IrregularPuzzleGenerator(img_path, n_pieces=n_pieces,
                                        amplitude=12, seed=base_seed+ep,
                                        min_area_frac=0.005)
        gen.generate()
        ref = cv.imread(img_path)
        ref = cv.resize(ref, (800, int(800 * gen.H / gen.W)))
        env = PositionEnv(gen, ref)
        obs, _ = env.reset(seed=0)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(0)  # always top-1
            done = term or trunc
        d = max(info['n_pieces']-1, 1)
        results.append(info['correct_placed']/d)
    return np.mean(results)*100, np.std(results)*100

# Train on varied seeds and images
N_PIECES = 20
print(f"\n=== Training Agent 2 (position selector, {N_PIECES} pieces) ===")

env_fns = []
for img in images[:3]:
    for seed in range(4):
        env_fns.append(make_env_fn(img, N_PIECES, seed))

vec_env = VecMonitor(DummyVecEnv(env_fns))
model   = PPO('MlpPolicy', vec_env, verbose=1, seed=42,
              learning_rate=3e-4, n_steps=512, batch_size=128,
              n_epochs=10, ent_coef=0.05, clip_range=0.2, gamma=0.99)

model.learn(total_timesteps=500_000, progress_bar=True)
model.save(f'{SAVE_DIR}/agent2_position')

print("\n=== Evaluation ===")
img = images[0]
avg, std = evaluate(model, img, N_PIECES)
g_avg, g_std = greedy_baseline(img, img, N_PIECES) if False else \
               greedy_baseline(img, N_PIECES)
print(f"Agent 2 PPO: {avg:.1f}% ± {std:.1f}%")
print(f"Greedy (top-1): {g_avg:.1f}% ± {g_std:.1f}%")
print(f"PPO vs Greedy: {avg-g_avg:+.1f}pp")
print(f"\nSaved: {SAVE_DIR}/agent2_position.zip")
