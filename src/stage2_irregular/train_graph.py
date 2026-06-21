import sys, os, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from irregular_generator import IrregularPuzzleGenerator
from irregular_edge_extractor import IrregularEdgeExtractor
from irregular_compatibility import build_compatibility_matrix
from graph_env import GlobalGraphEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

TRAIN_IMG = '/home/sahil/puzzle_rl/data/test_images/IMG_0099.JPG'
SAVE_DIR  = '/home/sahil/puzzle_rl/models/stage2_irregular'
os.makedirs(SAVE_DIR, exist_ok=True)
N_PIECES  = 25

def build_env(img_path, n_pieces, seed=42):
    gen = IrregularPuzzleGenerator(img_path, n_pieces=n_pieces,
                                    amplitude=12, seed=seed, min_area_frac=0.005)
    gen.generate()
    descriptors = IrregularEdgeExtractor(gen).extract_all()
    edge_adj    = gen.get_edge_adjacency(dist_thresh=10.0)
    matrix, piece_ids = build_compatibility_matrix(descriptors, max_edges=10)
    return GlobalGraphEnv(gen, descriptors, matrix, piece_ids, edge_adj)

def make_env_fn(img_path, n_pieces, seed):
    def _init():
        return Monitor(build_env(img_path, n_pieces, seed=seed))
    return _init

def evaluate(model, img_path, n_pieces, n_ep=15, base_seed=200):
    results, actions_used = [], []
    for ep in range(n_ep):
        env = build_env(img_path, n_pieces, seed=base_seed+ep)
        obs, _ = env.reset(seed=0)
        done = False
        ep_actions = []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            ep_actions.append(int(action))
            obs, r, term, trunc, info = env.step(int(action))
            done = term or trunc
        d = max(info['n_pieces'] - 4, 1)
        results.append(info['correct_placed'] / d)
        actions_used.extend(ep_actions)
    avg_action = np.mean(actions_used)
    return np.mean(results)*100, np.std(results)*100, avg_action

def baseline(img_path, n_pieces, action, n_ep=15, base_seed=200):
    results = []
    for ep in range(n_ep):
        env = build_env(img_path, n_pieces, seed=base_seed+ep)
        obs, _ = env.reset(seed=0)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(min(action, env.action_space.n-1))
            done = term or trunc
        d = max(info['n_pieces'] - 4, 1)
        results.append(info['correct_placed'] / d)
    return np.mean(results)*100, np.std(results)*100

print(f"Training: {N_PIECES} pieces, varied seeds for generalisation")

env_fns = [make_env_fn(TRAIN_IMG, N_PIECES, seed=s) for s in range(6)]
vec_env = VecMonitor(DummyVecEnv(env_fns))

model = PPO('MlpPolicy', vec_env, verbose=1, seed=42,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=128,
            n_epochs=10,
            ent_coef=0.05,
            clip_range=0.2,
            gamma=0.99)

model.learn(total_timesteps=500_000, progress_bar=True)
model.save(f'{SAVE_DIR}/ppo_graph_v1')

print("\n=== Evaluation (held-out seeds 200-214) ===")
avg, std, avg_act = evaluate(model, TRAIN_IMG, N_PIECES)
print(f"PPO:          {avg:.1f}% +- {std:.1f}%  (avg action used: {avg_act:.2f})")

b0, b0s = baseline(TRAIN_IMG, N_PIECES, 0)
print(f"Baseline a=0: {b0:.1f}% +- {b0s:.1f}%")

b4, b4s = baseline(TRAIN_IMG, N_PIECES, 4)
print(f"Baseline a=4: {b4:.1f}% +- {b4s:.1f}%")

print(f"\nPPO vs greedy: {avg-b0:+.1f}pp")
print(f"Done. Model: {SAVE_DIR}/ppo_graph_v1.zip")
