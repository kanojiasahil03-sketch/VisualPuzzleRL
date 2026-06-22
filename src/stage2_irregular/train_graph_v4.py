"""
train_graph_v4.py - Improved Agent 1 training
Key improvements over v3:
- Trains on 25, 50, 100 pieces (not just 25)
- Multiple images (not just one)
- Updated amplitude and min_area_frac
- More training steps (3M)
- Better hyperparameters
"""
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

IMG_DIR  = '/home/sahil/puzzle_rl/data/test_images'
SAVE_DIR = '/home/sahil/puzzle_rl/models/stage2_irregular'
os.makedirs(SAVE_DIR, exist_ok=True)

images = sorted(glob.glob(f'{IMG_DIR}/*.JPG') +
                glob.glob(f'{IMG_DIR}/*.jpg') +
                glob.glob(f'{IMG_DIR}/*.jpeg'))[:4]
print(f"Training images: {[os.path.basename(i) for i in images]}")

PIECE_COUNTS = [25, 50, 100]

def build_env(img_path, n_pieces, seed=42):
    gen = IrregularPuzzleGenerator(img_path, n_pieces=n_pieces,
                                    amplitude=4, seed=seed,
                                    min_area_frac=0.0001)
    gen.generate()
    descriptors = IrregularEdgeExtractor(gen).extract_all()
    edge_adj    = gen.get_edge_adjacency(dist_thresh=10.0)
    matrix, piece_ids = build_compatibility_matrix(descriptors, max_edges=20)
    return GlobalGraphEnv(gen, descriptors, matrix, piece_ids, edge_adj)

def make_env_fn(img_path, n_pieces, seed):
    def _init():
        return Monitor(build_env(img_path, n_pieces, seed=seed))
    return _init

def evaluate(model, img_path, n_pieces, n_ep=10, base_seed=500):
    results = []
    for ep in range(n_ep):
        try:
            env = build_env(img_path, n_pieces, seed=base_seed+ep)
            obs, _ = env.reset(seed=0)
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(int(action))
                done = term or trunc
            d = max(info['n_pieces']-4, 1)
            results.append(info['correct_placed']/d)
        except:
            pass
    return np.mean(results)*100 if results else 0, np.std(results)*100 if results else 0

def greedy_eval(img_path, n_pieces, n_ep=10, base_seed=500):
    results = []
    for ep in range(n_ep):
        try:
            env = build_env(img_path, n_pieces, seed=base_seed+ep)
            obs, _ = env.reset(seed=0)
            done = False
            while not done:
                obs, r, term, trunc, info = env.step(0)
                done = term or trunc
            d = max(info['n_pieces']-4, 1)
            results.append(info['correct_placed']/d)
        except:
            pass
    return np.mean(results)*100 if results else 0

# Build diverse training environments
print("\nBuilding training environments...")
env_fns = []
for img in images:
    for n in PIECE_COUNTS:
        for seed in range(3):
            env_fns.append(make_env_fn(img, n, seed))

print(f"Total environments: {len(env_fns)}")
vec_env = VecMonitor(DummyVecEnv(env_fns))

# Load v3 as starting point and continue training
MODEL_V3 = f'{SAVE_DIR}/ppo_graph_v3.zip'
if os.path.exists(MODEL_V3):
    print("Loading v3 as base...")
    model = PPO.load(MODEL_V3, env=vec_env)
    model.set_env(vec_env)
else:
    print("Starting fresh...")
    model = PPO('MlpPolicy', vec_env, verbose=1, seed=42,
                learning_rate=1e-4, n_steps=512, batch_size=256,
                n_epochs=10, ent_coef=0.01, clip_range=0.2, gamma=0.99)

model.verbose = 1
model.learn(total_timesteps=3_000_000, progress_bar=True,
            reset_num_timesteps=False)
model.save(f'{SAVE_DIR}/ppo_graph_v4')
print(f"\nSaved: ppo_graph_v4.zip")

# Evaluate
print("\n=== Evaluation ===")
img = images[0]
for n in [25, 50, 100]:
    try:
        ppo_avg, ppo_std = evaluate(model, img, n)
        g_avg = greedy_eval(img, n)
        print(f"  {n}p: PPO={ppo_avg:.1f}%±{ppo_std:.1f}% "
              f"Greedy={g_avg:.1f}% Diff={ppo_avg-g_avg:+.1f}pp")
    except Exception as e:
        print(f"  {n}p: Error - {e}")
