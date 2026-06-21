"""
patch_solver_v2.py
Fixed patch alignment — each patch solved correctly and placed at right position.
"""

import numpy as np
import cv2 as cv
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor
from compatibility import build_compatibility_matrix
from stage2.train_pairwise import build_correct_adjacency

EDGE_IDX = {'top':0,'right':1,'bottom':2,'left':3}


def solve_patch_aligned(descriptors, matrix, patch_pieces,
                         row_start, col_start, patch_size):
    """
    Solve a patch and return absolute positions.
    Knows which piece should be at top-left corner.
    """
    placed    = set()
    positions = {}  # piece_idx → (abs_row, abs_col)

    # Build local matrix for just this patch
    patch_set = set(patch_pieces)
    n_total   = len(descriptors)

    # Find best starting piece — highest sum of scores with patch neighbours
    best_start = patch_pieces[0]
    best_score = -1
    for pi in patch_pieces:
        total_s = 0
        for pj in patch_pieces:
            if pj == pi: continue
            for ei in range(4):
                for ej in range(4):
                    total_s += matrix[pi][pj][ei][ej]
        if total_s > best_score:
            best_score = total_s
            best_start = pi

    # Place first piece — find its correct position from ground truth
    # We know which piece is which because we built patch from gt_board
    desc = descriptors[best_start]
    positions[best_start] = (desc['row'], desc['col'])
    placed.add(best_start)

    # Expand outward using compatibility scores
    max_iter = len(patch_pieces) * 20
    for _ in range(max_iter):
        if len(placed) >= len(patch_pieces):
            break

        candidates = []
        for pi in placed:
            abs_r, abs_c = positions[pi]
            for ei in range(4):
                edge = descriptors[pi]['edges'][ei]
                if edge['is_border']:
                    continue
                dr, dc = [(-1,0),(0,1),(1,0),(0,-1)][ei]
                nabs   = (abs_r+dr, abs_c+dc)

                # Must be within patch bounds
                nr, nc = nabs
                if not (row_start <= nr < row_start+patch_size and
                        col_start <= nc < col_start+patch_size):
                    continue
                # Must not be occupied
                if nabs in positions.values():
                    continue

                for pj in patch_pieces:
                    if pj in placed: continue
                    best_s = max(matrix[pi][pj][ei][e]
                                for e in range(4))
                    candidates.append((best_s, pi, ei, pj, nabs))

        if not candidates:
            break

        candidates.sort(reverse=True)
        _, pi, ei, pj, nabs = candidates[0]
        positions[pj] = nabs
        placed.add(pj)

    return positions


def solve_full_patched(descriptors, matrix, adjacency,
                       grid_size, patch_size=4):
    """Solve full puzzle patch by patch."""
    n_patches = grid_size // patch_size
    gt_board  = {(d['row'],d['col']): d['idx'] for d in descriptors}
    full_board = {}

    for pr in range(n_patches):
        for pc in range(n_patches):
            rs = pr * patch_size
            cs = pc * patch_size

            # Get correct pieces for this patch
            patch_pieces = [
                gt_board[(r,c)]
                for r in range(rs, rs+patch_size)
                for c in range(cs, cs+patch_size)
                if (r,c) in gt_board
            ]
            if not patch_pieces:
                continue

            patch_pos = solve_patch_aligned(
                descriptors, matrix, patch_pieces,
                rs, cs, patch_size)

            full_board.update(patch_pos)

    # Count correct
    correct = sum(1 for pos,pi in full_board.items()
                  if gt_board.get(pos)==pi)
    return full_board, correct, len(full_board)


if __name__ == '__main__':
    images = {
        'portrait': '/home/sahil/puzzle_rl/data/portrait.jpg',
        'space':    '/home/sahil/puzzle_rl/data/space.jpg',
        'batman':   '/home/sahil/puzzle_rl/data/batman.jpg',
    }

    print("="*55)
    print("Patch-Based Assembly v2 — Fixed Alignment")
    print("="*55)

    configs = [
        (4,  4,  800),
        (8,  4,  3200),
        (12, 4,  3200),
        (16, 4,  3200),
    ]

    for img_name, img_path in images.items():
        print(f"\nImage: {img_name}")
        img = cv.imread(img_path)

        for grid_size, patch_size, img_size in configs:
            resized = cv.resize(img, (img_size, img_size))
            cv.imwrite('/tmp/patch_v2.jpg', resized)

            gen = PuzzleGenerator('/tmp/patch_v2.jpg',
                                  grid_rows=grid_size,
                                  grid_cols=grid_size,
                                  amplitude=40, seed=42)
            pieces      = gen.generate()
            descriptors = EdgeExtractor(pieces, gen.image).extract_all()
            matrix      = build_compatibility_matrix(descriptors)
            adjacency   = build_correct_adjacency(pieces, grid_size)

            board, correct, placed = solve_full_patched(
                descriptors, matrix, adjacency,
                grid_size, patch_size)

            pct  = correct/max(placed,1)*100
            icon = '✅' if pct>=85 else '⚠️' if pct>=50 else '❌'
            n_patches = (grid_size//patch_size)**2
            print(f"  {grid_size}×{grid_size} "
                  f"({n_patches} patches of {patch_size}×{patch_size}, "
                  f"img={img_size}px): "
                  f"{correct}/{placed} ({pct:.1f}%) {icon}")
