import sys
import os
import numpy as np
import cv2 as cv
sys.path.insert(0, os.path.dirname(__file__))

from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor
from compatibility import build_compatibility_matrix
from puzzle_env import PuzzleEnv

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor


def make_puzzle(seed, amplitude=50):
    test_img = np.zeros((600, 800, 3), dtype=np.uint8)
    test_img[0:200,   0:267]  = [255, 100, 100]
    test_img[0:200,   267:533]= [100, 255, 100]
    test_img[0:200,   533:800]= [100, 100, 255]
    test_img[200:400, 0:267]  = [255, 255, 100]
    test_img[200:400, 267:533]= [255, 100, 255]
    test_img[200:400, 533:800]= [100, 255, 255]
    test_img[400:600, 0:267]  = [200, 150, 100]
    test_img[400:600, 267:533]= [150, 200, 100]
    test_img[400:600, 533:800]= [100, 150, 200]
    rng = np.random.RandomState(seed)
    noise = rng.randint(0, 30, test_img.shape, dtype=np.uint8)
    test_img = cv.add(test_img, noise)
    img_path = f'/tmp/puzzle_{seed}.png'
    cv.imwrite(img_path, test_img)

    gen = PuzzleGenerator(img_path, grid_rows=3, grid_cols=3,
                          amplitude=amplitude, seed=seed)
    pieces = gen.generate()
    extractor = EdgeExtractor(pieces, gen.image)
    descriptors = extractor.extract_all()
    matrix = build_compatibility_matrix(descriptors)
    correct_pos = {p['idx']: p['correct_position'] for p in pieces}
    return descriptors, matrix, correct_pos


def main():
    print("=" * 50)
    print("PPO Puzzle Solver Training")
    print("=" * 50)

    os.makedirs('/home/sahil/puzzle_rl/models', exist_ok=True)
    os.makedirs('/home/sahil/puzzle_rl/results', exist_ok=True)

    print("\nBuilding training environment...")
    descriptors, matrix, correct_pos = make_puzzle(seed=42)

    env      = Monitor(PuzzleEnv(descriptors, matrix, correct_pos))
    eval_env = Monitor(PuzzleEnv(descriptors, matrix, correct_pos))

    print(f"Obs space:    {env.observation_space.shape}")
    print(f"Action space: {env.action_space.n}")

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path='/home/sahil/puzzle_rl/models/',
        log_path='/home/sahil/puzzle_rl/results/',
        eval_freq=5_000,
        n_eval_episodes=20,
        deterministic=True,
        verbose=1
    )

    model = PPO(
        'MlpPolicy', env,
        verbose=1,
        seed=42,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10
    )

    print("\nTraining PPO agent...")
    model.learn(
        total_timesteps=300_000,
        callback=eval_cb,
        progress_bar=True
    )

    model.save('/home/sahil/puzzle_rl/models/ppo_puzzle_final')
    print("\nModel saved!")

    # Final evaluation
    print("\n=== Final Evaluation ===")
    correct_total = 0
    n_episodes    = 100
    env_eval = PuzzleEnv(descriptors, matrix, correct_pos)

    for ep in range(n_episodes):
        obs, _ = env_eval.reset(seed=ep)
        done   = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env_eval.step(int(action))
            done = terminated or truncated
        correct_total += sum(
            1 for i in range(env_eval.n_pieces)
            if env_eval.board[i] >= 0
            and env_eval.board[i] == correct_pos.get(env_eval.board[i], -2)
        )

    avg = correct_total / n_episodes
    pct = avg / 9 * 100
    print(f"Average correct: {avg:.2f}/9 ({pct:.1f}%)")
    if pct >= 85:
        print(f"Target achieved ✅")
    else:
        print(f"Below target — needs more training")


if __name__ == '__main__':
    main()