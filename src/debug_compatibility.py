"""
debug_compatibility.py
Visualises edge normalisation and compatibility scoring
to find why accuracy is 0%.
"""

import numpy as np
import cv2 as cv
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor, normalise_edge, resample_edge

# ── Generate test puzzle ──────────────────────────────────────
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
noise = np.random.randint(0, 30, test_img.shape, dtype=np.uint8)
test_img = cv.add(test_img, noise)
cv.imwrite('/tmp/test_image.png', test_img)

gen = PuzzleGenerator('/tmp/test_image.png',
                      grid_rows=3, grid_cols=3,
                      amplitude=25, seed=42)
pieces = gen.generate()
extractor = EdgeExtractor(pieces, gen.image)
descriptors = extractor.extract_all()

# ── Test known correct pair ───────────────────────────────────
# Piece 0 (row=0,col=0) right edge should match Piece 1 (row=0,col=1) left edge
# Piece 0 (row=0,col=0) bottom edge should match Piece 3 (row=1,col=0) top edge

print("=== KNOWN CORRECT PAIRS ===")
print()

def test_pair(name, desc_a, edge_a_idx, desc_b, edge_b_idx):
    edge_a = desc_a['edges'][edge_a_idx]
    edge_b = desc_b['edges'][edge_b_idx]

    norm_a = np.array(edge_a['normalised'])
    norm_b = np.array(edge_b['normalised'])

    # Mirror B
    mirror_b = norm_b.copy()
    mirror_b[:, 1] = -mirror_b[:, 1]
    mirror_b = mirror_b[::-1]

    # Distances
    from edge_extractor import resample_edge
    a_r = resample_edge(norm_a, 50)
    b_r = resample_edge(mirror_b, 50)
    distances = np.linalg.norm(a_r - b_r, axis=1)
    mean_dist = np.mean(distances)

    shape_s = 1.0 / (1.0 + mean_dist * 10)

    print(f"{name}")
    print(f"  Edge A ({edge_a['name']}): start={norm_a[0]} end={norm_a[-1]}")
    print(f"  Edge B ({edge_b['name']}): start={norm_b[0]} end={norm_b[-1]}")
    print(f"  Mirror B: start={mirror_b[0]} end={mirror_b[-1]}")
    print(f"  Mean distance: {mean_dist:.4f}")
    print(f"  Shape score: {shape_s:.4f}")
    print(f"  Y deviations of A: min={norm_a[:,1].min():.3f} max={norm_a[:,1].max():.3f}")
    print(f"  Y deviations of B: min={norm_b[:,1].min():.3f} max={norm_b[:,1].max():.3f}")
    print()
    return shape_s

# Correct pairs
s1 = test_pair("P0.right vs P1.left (CORRECT)",
               descriptors[0], 1, descriptors[1], 3)
s2 = test_pair("P0.bottom vs P3.top (CORRECT)",
               descriptors[0], 2, descriptors[3], 0)

# Wrong pairs
s3 = test_pair("P0.right vs P2.left (WRONG)",
               descriptors[0], 1, descriptors[2], 3)
s4 = test_pair("P0.bottom vs P1.top (WRONG)",
               descriptors[0], 2, descriptors[1], 0)

print("=== SUMMARY ===")
print(f"Correct pair scores:  {s1:.4f}, {s2:.4f}")
print(f"Wrong pair scores:    {s3:.4f}, {s4:.4f}")
print()
if s1 > s3 and s2 > s4:
    print("Shape score is discriminative ✅")
else:
    print("Shape score needs fixing ❌")
    print()
    print("Likely cause: normalisation not aligning edges correctly")
    print("Fix: check that edge direction is consistent")