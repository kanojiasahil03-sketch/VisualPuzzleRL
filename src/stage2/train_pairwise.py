import sys
import os
import numpy as np
import cv2 as cv
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor
from compatibility import build_compatibility_matrix
from stage2.pairwise_env import PairwiseEnv

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


def build_correct_adjacency(pieces, grid_cols):
    adjacency = {}
    n_rows = max(p['row'] for p in pieces) + 1
    for piece in pieces:
        row = piece['row']
        col = piece['col']
        idx = piece['idx']
        if col + 1 < grid_cols:
            adjacency[(idx, 1)] = (row * grid_cols + col + 1, 3)
        if row + 1 < n_rows:
            adjacency[(idx, 2)] = ((row + 1) * grid_cols + col, 0)
        if col > 0:
            adjacency[(idx, 3)] = (row * grid_cols + col - 1, 1)
        if row > 0:
            adjacency[(idx, 0)] = ((row - 1) * grid_cols + col, 2)
    return adjacency


def make_env(img_path, grid_size, seed=42):
    img = cv.imread(img_path)
    img = cv.resize(img, (800, 800))
    tmp = f'/tmp/stage2_{grid_size}.jpg'
    cv.imwrite(tmp, img)

    gen = PuzzleGenerator(tmp, grid_rows=grid_size,
                          grid_cols=grid_size,
                          amplitude=40, seed=seed)
    pieces      = gen.generate()
    extractor   = EdgeExtractor(pieces, gen.image)
    descriptors = extractor.extract_all()
    matrix      = build_compatibility_matrix(descriptors)
    adjacency   = build_correct_adjacency(pieces, grid_size)

    env = PairwiseEnv(descriptors, matrix, adjacency)
    return env, pieces, descriptors, matrix, adjacency


if __name__ == '__main__':
    IMAGE = '/tmp/sahil.jpg'

    print("=" * 50)
    print("Stage 2 — Pairwise Matching Training")
    print("=" * 50)

    for grid_size in [3, 4, 5]:
        n = grid_size ** 2
        print(f"\nTraining {grid_size}x{grid_size} ({n} pieces)...")

        env, pieces, descriptors, matrix, adjacency = make_env(
            IMAGE, grid_size)

        os.makedirs('/home/sahil/puzzle_rl/models/stage2', exist_ok=True)

        model = PPO('MlpPolicy', Monitor(env),
                    verbose=0, seed=42,
                    learning_rate=3e-4,
                    n_steps=2048,
                    batch_size=128,
                    n_epochs=10)

        model.learn(total_timesteps=300_000, progress_bar=True)
        model.save(
            f'/home/sahil/puzzle_rl/models/stage2/ppo_{grid_size}x{grid_size}')

        correct_total = 0
        n_episodes    = 20
        test_env      = PairwiseEnv(descriptors, matrix, adjacency)

        for ep in range(n_episodes):
            obs, _ = test_env.reset(seed=ep)
            done   = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, terminated, truncated, info = test_env.step(int(action))
                done = terminated or truncated
            correct_total += info['pieces_placed']

        avg = correct_total / n_episodes
        pct = avg / n * 100
        print(f"Result: {avg:.1f}/{n} pieces placed ({pct:.1f}%)")

    print("\nStage 2 training complete!")