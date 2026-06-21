"""
visualise_irregular.py
Generate scattered / PPO-solved / ground-truth comparison image
for the irregular (no-grid) puzzle assembly.
"""
import sys, os
import numpy as np
import cv2 as cv
sys.path.insert(0, os.path.dirname(__file__))

from irregular_generator import IrregularPuzzleGenerator
from irregular_edge_extractor import IrregularEdgeExtractor
from irregular_compatibility import build_compatibility_matrix
from graph_env import GlobalGraphEnv
from stable_baselines3 import PPO

TRAIN_IMG = '/home/sahil/puzzle_rl/data/test_images/IMG_0099.JPG'
MODEL_PATH = '/home/sahil/puzzle_rl/models/stage2_irregular/ppo_graph_v3'
OUT_DIR    = '/home/sahil/puzzle_rl/results/stage2_irregular'
os.makedirs(OUT_DIR, exist_ok=True)

N_PIECES = 25
SEED     = 42

# Build puzzle
gen = IrregularPuzzleGenerator(TRAIN_IMG, n_pieces=N_PIECES,
                                amplitude=12, seed=SEED, min_area_frac=0.005)
gen.generate()
piece_images = gen.extract_piece_images(use_wavy=True)
descriptors  = IrregularEdgeExtractor(gen).extract_all()
edge_adj     = gen.get_edge_adjacency(dist_thresh=10.0)
matrix, piece_ids = build_compatibility_matrix(descriptors, max_edges=10)

env   = GlobalGraphEnv(gen, descriptors, matrix, piece_ids, edge_adj)
model = PPO.load(MODEL_PATH)

# Run PPO
obs, _ = env.reset(seed=0)
done = False
placement_order = []  # (pa, ea, pb, eb, correct)
while not done:
    action, _ = model.predict(obs, deterministic=True)
    active = env._get_active_pairs()
    if active and action < len(active):
        score, pa, ea, pb, eb = active[min(int(action), len(active)-1)]
        true_partner = edge_adj.get((pa, ea))
        correct = true_partner is not None and true_partner[0] == pb
        placement_order.append((pa, ea, pb, eb, correct))
    obs, r, term, trunc, info = env.step(int(action))
    done = term or trunc

correct = info['correct_placed']
total   = max(info['n_pieces'] - 4, 1)
pct     = 100 * correct / total
print(f"PPO result: {correct}/{total} = {pct:.1f}%")

H, W = gen.H, gen.W

# ── Panel 1: Scattered pieces ────────────────────────────────────────
def make_scattered(piece_images, canvas_size):
    canvas = np.ones((*canvas_size, 3), dtype=np.uint8) * 240
    np.random.seed(7)
    for img in piece_images:
        ph, pw = img.shape[:2]
        max_y = max(canvas_size[0] - ph, 1)
        max_x = max(canvas_size[1] - pw, 1)
        y = np.random.randint(0, max_y)
        x = np.random.randint(0, max_x)
        # paste with grey masking
        region = canvas[y:y+ph, x:x+pw]
        grey = np.all(np.abs(img.astype(int) - 200) < 10, axis=2)
        mask = ~grey
        region[mask] = img[mask]
        canvas[y:y+ph, x:x+pw] = region
    return canvas

canvas_size = (H, W)
scattered = make_scattered(piece_images, canvas_size)

# ── Panel 2: PPO solved — reconstruct by placing pieces at true positions ──
solved = np.ones((H, W, 3), dtype=np.uint8) * 240
piece_by_idx = {p['idx']: p for p in gen.pieces}
img_by_idx   = {p['idx']: piece_images[i] for i, p in enumerate(gen.pieces)}

for pid in env.placed:
    p = piece_by_idx[pid]
    poly = p['polygon_wavy']
    img  = img_by_idx[pid]
    x, y, pw, ph = p['bbox']

    mask = np.zeros((H, W), dtype=np.uint8)
    cv.fillPoly(mask, [poly], 255)

    piece_full = gen.image.copy()
    piece_full[mask == 0] = [240, 240, 240]
    solved[mask > 0] = piece_full[mask > 0]

# Draw cut lines
for p in gen.pieces:
    poly = p['polygon_wavy']
    cv.polylines(solved, [poly], isClosed=True,
                 color=(255,255,255), thickness=2)

# ── Panel 3: Ground truth ─────────────────────────────────────────────
ground_truth = gen.image.copy()
for p in gen.pieces:
    cv.polylines(ground_truth, [p['polygon_wavy']], isClosed=True,
                 color=(255,255,255), thickness=2)

# ── Combine panels with labels ────────────────────────────────────────
def add_label(img, text, color=(30,30,30)):
    out = img.copy()
    cv.rectangle(out, (0,0), (out.shape[1], 50), (240,240,240), -1)
    cv.putText(out, text, (15, 35),
               cv.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return out

p1 = add_label(scattered,    f"Scattered ({len(gen.pieces)} pieces)")
p2 = add_label(solved,       f"PPO Solved ({correct}/{total} = {pct:.1f}%)",
               color=(0,120,0) if pct >= 75 else (0,0,180))
p3 = add_label(ground_truth, "Ground Truth")

# Resize all to same width for side-by-side
target_w = 600
def resize_to_width(img, w):
    h = int(img.shape[0] * w / img.shape[1])
    return cv.resize(img, (w, h))

p1 = resize_to_width(p1, target_w)
p2 = resize_to_width(p2, target_w)
p3 = resize_to_width(p3, target_w)

# Match heights
max_h = max(p1.shape[0], p2.shape[0], p3.shape[0])
def pad_height(img, h):
    pad = np.ones((h - img.shape[0], img.shape[1], 3), dtype=np.uint8) * 240
    return np.vstack([img, pad])

p1 = pad_height(p1, max_h)
p2 = pad_height(p2, max_h)
p3 = pad_height(p3, max_h)

comparison = np.hstack([p1, p2, p3])
out_path = f'{OUT_DIR}/irregular_25p_comparison.png'
cv.imwrite(out_path, comparison)
print(f"Saved: {out_path}")
