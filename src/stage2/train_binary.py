import sys
import os
import numpy as np
import cv2 as cv
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor
from compatibility import build_compatibility_matrix
from stage2.binary_env import BinaryEdgeEnv
from stage2.train_pairwise import build_correct_adjacency

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


def make_binary_env(img_path, grid_size, seed=42):
    img = cv.imread(img_path)
    img = cv.resize(img, (800, 800))
    tmp = f'/tmp/binary_{grid_size}.jpg'
    cv.imwrite(tmp, img)

    gen = PuzzleGenerator(tmp, grid_rows=grid_size,
                          grid_cols=grid_size,
                          amplitude=40, seed=seed)
    pieces      = gen.generate()
    extractor   = EdgeExtractor(pieces, gen.image)
    descriptors = extractor.extract_all()
    matrix      = build_compatibility_matrix(descriptors)
    adjacency   = build_correct_adjacency(pieces, grid_size)

    env = BinaryEdgeEnv(descriptors, matrix, adjacency)
    return env, descriptors, matrix, adjacency, gen, pieces


def evaluate_binary(model, descriptors, matrix, adjacency, grid_size,
                    n_episodes=20):
    """Evaluate binary classifier accuracy."""
    from stage2.binary_env import BinaryEdgeEnv
    env = BinaryEdgeEnv(descriptors, matrix, adjacency)

    correct_total = 0
    total_pairs   = 0

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        done   = False
        ep_correct = 0
        ep_total   = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            ep_correct += info['correct']
            ep_total   += 1

        correct_total += ep_correct
        total_pairs   += ep_total

    accuracy = correct_total / max(total_pairs, 1) * 100
    return accuracy


if __name__ == '__main__':
    IMAGE = '/tmp/sahil.jpg'

    print("=" * 50)
    print("Stage 2 — Binary RL Edge Classifier")
    print("=" * 50)

    # Train on 3x3
    print("\nTraining on 3x3...")
    env, descriptors, matrix, adjacency, gen, pieces = make_binary_env(
        IMAGE, 3)

    print(f"Obs space: {env.observation_space.shape}")
    print(f"Action space: {env.action_space.n}")
    print(f"Positive pairs: {len(env.pos_pairs)}")
    print(f"Negative pairs: {len(env.neg_pairs)}")

    os.makedirs('/home/sahil/puzzle_rl/models/stage2', exist_ok=True)

    model = PPO('MlpPolicy', Monitor(env),
                verbose=0, seed=42,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=128,
                n_epochs=10)

    model.learn(total_timesteps=500_000, progress_bar=True)
    model.save('/home/sahil/puzzle_rl/models/stage2/binary_classifier')
    print("Model saved!")

    # Test on multiple grid sizes WITHOUT retraining
    print("\n=== Testing on multiple grid sizes (no retraining) ===")
    results = {}

    for grid_size in [3, 4, 5, 6, 7, 8]:
        _, desc, mat, adj, _, _ = make_binary_env(IMAGE, grid_size)
        acc = evaluate_binary(model, desc, mat, adj, grid_size)
        results[grid_size] = acc
        icon = '✅' if acc >= 85 else '⚠️' if acc >= 50 else '❌'
        print(f"{grid_size}x{grid_size} ({grid_size**2} pieces): "
              f"{acc:.1f}% {icon}")

    print("\n=== KEY RESULT ===")
    print("One model trained on 3x3 — tested on all sizes")
    print("This is what scalability looks like")