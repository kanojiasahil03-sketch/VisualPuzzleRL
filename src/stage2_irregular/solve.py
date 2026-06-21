"""
solve.py - Run irregular puzzle solver on any image.
Usage: python3 solve.py <image_path> [n_pieces] [seeds]
Examples:
  python3 solve.py data/test_images/IMG_0099.JPG
  python3 solve.py data/test_images/IMG_0099.JPG 25
  python3 solve.py data/test_images/IMG_0099.JPG 50 5
"""
import sys, os
import numpy as np
import cv2 as cv
sys.path.insert(0, '/home/sahil/puzzle_rl/src/stage2_irregular')

from irregular_generator import IrregularPuzzleGenerator
from irregular_edge_extractor import IrregularEdgeExtractor
from irregular_compatibility import build_compatibility_matrix
from graph_env import GlobalGraphEnv
from stable_baselines3 import PPO

# ── Arguments ────────────────────────────────────────────
IMG_PATH  = sys.argv[1] if len(sys.argv) > 1 else 'data/test_images/IMG_0099.JPG'
N_PIECES  = int(sys.argv[2]) if len(sys.argv) > 2 else 25
N_SEEDS   = int(sys.argv[3]) if len(sys.argv) > 3 else 5
SEEDS     = [42, 123, 256, 789, 1024][:N_SEEDS]
MODEL     = '/home/sahil/puzzle_rl/models/stage2_irregular/ppo_graph_v3'
OUT_DIR   = '/home/sahil/puzzle_rl/results/stage2_irregular'
os.makedirs(OUT_DIR, exist_ok=True)

print(f"\n{'='*55}")
print(f"Image:   {os.path.basename(IMG_PATH)}")
print(f"Pieces:  {N_PIECES}")
print(f"Seeds:   {SEEDS}")
print(f"{'='*55}")

def build_env(img_path, n_pieces, seed):
    gen = IrregularPuzzleGenerator(img_path, n_pieces=n_pieces,
                                    amplitude=4, seed=seed, min_area_frac=0.0001)
    gen.generate()
    descriptors = IrregularEdgeExtractor(gen).extract_all()
    edge_adj    = gen.get_edge_adjacency(dist_thresh=10.0)
    matrix, piece_ids = build_compatibility_matrix(descriptors, max_edges=20)
    return gen, GlobalGraphEnv(gen, descriptors, matrix, piece_ids, edge_adj)

model = PPO.load(MODEL)

# ── Run 5 seeds ──────────────────────────────────────────
ppo_results, greedy_results = [], []
best_seed, best_pct = SEEDS[0], 0
best_gen, best_env = None, None

for seed in SEEDS:
    gen, env = build_env(IMG_PATH, N_PIECES, seed)

    # PPO
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(action))
        done = term or trunc
    d = max(info['n_pieces'] - 4, 1)
    pct = 100 * info['correct_placed'] / d
    ppo_results.append(pct)
    print(f"Seed {seed:4d} | PPO: {pct:.1f}%", end="")

    if pct > best_pct:
        best_pct = pct
        best_seed = seed
        best_gen  = gen
        best_env_info = info

    # Greedy baseline
    _, env2 = build_env(IMG_PATH, N_PIECES, seed)
    obs, _ = env2.reset(seed=0)
    done = False
    while not done:
        obs, r, term, trunc, info2 = env2.step(0)
        done = term or trunc
    g_pct = 100 * info2['correct_placed'] / d
    greedy_results.append(g_pct)
    print(f"  |  Greedy: {g_pct:.1f}%")

ppo_mean, ppo_std = np.mean(ppo_results), np.std(ppo_results)
g_mean,   g_std   = np.mean(greedy_results), np.std(greedy_results)
diff = ppo_mean - g_mean

print(f"\n{'─'*55}")
print(f"PPO:     {ppo_mean:.1f}% ± {ppo_std:.1f}%")
print(f"Greedy:  {g_mean:.1f}% ± {g_std:.1f}%")
print(f"PPO vs Greedy: {diff:+.1f}pp")
print(f"{'─'*55}")

# ── Generate visual for best seed ───────────────────────
print(f"\nGenerating visual for best seed ({best_seed}, {best_pct:.1f}%)...")
gen = best_gen
gen.generate() if not gen.pieces else None

# Rebuild env for best seed to get placed pieces
_, env_vis = build_env(IMG_PATH, N_PIECES, best_seed)
piece_images = env_vis.gen.extract_piece_images(use_wavy=True)
obs, _ = env_vis.reset(seed=0)
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, r, term, trunc, info = env_vis.step(int(action))
    done = term or trunc

gen  = env_vis.gen
H, W = gen.H, gen.W
piece_by_idx = {p['idx']: p for p in gen.pieces}

# Scattered
scattered = np.ones((H,W,3), dtype=np.uint8)*240
np.random.seed(7)
for img in piece_images:
    ph,pw = img.shape[:2]
    y = np.random.randint(0,max(H-ph,1))
    x = np.random.randint(0,max(W-pw,1))
    grey = np.all(np.abs(img.astype(int)-200)<10,axis=2)
    region = scattered[y:y+ph,x:x+pw]
    region[~grey] = img[~grey]
    scattered[y:y+ph,x:x+pw] = region

# Solved
solved = np.ones((H,W,3),dtype=np.uint8)*240
for pid in env_vis.placed:
    p = piece_by_idx[pid]
    mask = np.zeros((H,W),dtype=np.uint8)
    cv.fillPoly(mask,[p['polygon_wavy']],255)
    solved[mask>0] = gen.image[mask>0]
for p in gen.pieces:
    cv.polylines(solved,[p['polygon_wavy']],True,(255,255,255),2)

# Ground truth
gt = gen.image.copy()
for p in gen.pieces:
    cv.polylines(gt,[p['polygon_wavy']],True,(255,255,255),2)

def label(img, text, good=True):
    out = img.copy()
    cv.rectangle(out,(0,0),(out.shape[1],50),(240,240,240),-1)
    col = (0,120,0) if good else (0,0,180)
    cv.putText(out,text,(15,35),cv.FONT_HERSHEY_SIMPLEX,0.8,col,2)
    return out

tw = 500
def rw(img):
    return cv.resize(img,(tw,int(img.shape[0]*tw/img.shape[1])))

d = max(info['n_pieces']-4,1)
p1 = label(rw(scattered), f"Scattered ({len(gen.pieces)}p)")
p2 = label(rw(solved), f"PPO {info['correct_placed']}/{d}={best_pct:.0f}% (seed {best_seed})", best_pct>=70)
p3 = label(rw(gt), "Ground Truth")

mh = max(p1.shape[0],p2.shape[0],p3.shape[0])
def pad(img):
    return np.vstack([img,np.ones((mh-img.shape[0],img.shape[1],3),dtype=np.uint8)*240])

name = os.path.splitext(os.path.basename(IMG_PATH))[0]
out  = f'{OUT_DIR}/{name}_{N_PIECES}p_result.png'
cv.imwrite(out, np.hstack([pad(p1),pad(p2),pad(p3)]))
print(f"Saved: {out}")
print(f"\nDone! Result: PPO {ppo_mean:.1f}±{ppo_std:.1f}% vs Greedy {g_mean:.1f}±{g_std:.1f}%")
