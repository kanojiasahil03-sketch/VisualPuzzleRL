import sys, os, glob
import numpy as np
import cv2 as cv
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor
from compatibility import build_compatibility_matrix
from stage2.progressive_env import ProgressiveEnv
from stage2.train_pairwise import build_correct_adjacency
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

IMG_DIR  = '/home/sahil/puzzle_rl/data/test_images'
SAVE_DIR = '/home/sahil/puzzle_rl/models/stage2'

def make_env_fn(img_path, grid_size, seed=42):
    def _init():
        img = cv.imread(img_path)
        img = cv.resize(img, (800, 800))
        tmp = f'/tmp/prog_{grid_size}_{seed}.jpg'
        cv.imwrite(tmp, img)
        gen = PuzzleGenerator(tmp, grid_rows=grid_size, grid_cols=grid_size, amplitude=40, seed=seed)
        pieces = gen.generate()
        descriptors = EdgeExtractor(pieces, gen.image).extract_all()
        matrix = build_compatibility_matrix(descriptors)
        adjacency = build_correct_adjacency(pieces, grid_size)
        return Monitor(ProgressiveEnv(descriptors, matrix, adjacency))
    return _init

def evaluate(model, img_path, grid_size, n_episodes=20):
    img = cv.imread(img_path)
    img = cv.resize(img, (800, 800))
    tmp = f'/tmp/eval_{grid_size}.jpg'
    cv.imwrite(tmp, img)
    gen = PuzzleGenerator(tmp, grid_rows=grid_size, grid_cols=grid_size, amplitude=40, seed=99)
    pieces = gen.generate()
    descriptors = EdgeExtractor(pieces, gen.image).extract_all()
    matrix = build_compatibility_matrix(descriptors)
    adjacency = build_correct_adjacency(pieces, grid_size)
    env = ProgressiveEnv(descriptors, matrix, adjacency)
    results = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(action))
            done = term or trunc
        results.append(info['pieces_placed'])
    avg = np.mean(results)
    std = np.std(results)
    pct = avg / (grid_size**2 - 1) * 100
    return avg, std, pct

images = sorted(glob.glob(f'{IMG_DIR}/*.JPG') + glob.glob(f'{IMG_DIR}/*.jpg'))
print(f"Images: {[os.path.basename(i) for i in images]}")

# Phase B: 4 envs (matching Phase A), mixed 3x3+4x4
print("\n=== Phase B: 3x3+4x4 fine-tune (500k steps, 4 envs) ===")
env_fns_b = []
for img in images[:2]:
    env_fns_b.append(make_env_fn(img, 3, seed=42))
    env_fns_b.append(make_env_fn(img, 4, seed=42))

vec_env_b = VecMonitor(DummyVecEnv(env_fns_b))  # 4 envs
model = PPO.load(f'{SAVE_DIR}/progressive_3x3_v2', env=vec_env_b)
model.learn(total_timesteps=500_000, progress_bar=True, reset_num_timesteps=False)
model.save(f'{SAVE_DIR}/progressive_3x3_v2')
print("Phase B done. Final evaluation...")
for gs in [3, 4, 5, 6, 8, 10]:
    avg, std, pct = evaluate(model, images[0], gs)
    icon = 'OK' if pct >= 70 else 'WARN' if pct >= 50 else 'FAIL'
    print(f"  {gs}x{gs}: {avg:.1f}+-{std:.1f} / {gs**2-1} -> {pct:.1f}% [{icon}]")

print(f"\nDone. Model: {SAVE_DIR}/progressive_3x3_v2.zip")
