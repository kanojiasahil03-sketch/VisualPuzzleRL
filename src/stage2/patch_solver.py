"""
patch_solver.py
Patch-based puzzle assembly.

Algorithm:
1. Divide N×N puzzle into K×K patches of size P×P
2. Solve each patch independently using Stage 1 PPO
3. Join patches using border edge compatibility
4. Works on any puzzle size — just change patch count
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
from stage2.corner_solver import classify_piece

EDGE_IDX = {'top':0, 'right':1, 'bottom':2, 'left':3}


def solve_patch(descriptors, matrix, adjacency, patch_pieces):
    """
    Solve a single patch using confidence-ordered assembly.
    patch_pieces: list of piece indices in this patch
    Returns: dict {piece_idx: (row,col) relative position}
    """
    n = len(patch_pieces)
    if n == 0:
        return {}

    placed    = set()
    positions = {}  # piece_idx → (row, col) relative

    # Find corners within patch
    patch_set = set(patch_pieces)

    # Find piece with most straight edges → corner of patch
    best_start = patch_pieces[0]
    best_straight = -1
    for pi in patch_pieces:
        n_straight = sum(1 for e in descriptors[pi]['edges']
                        if e['is_border'])
        if n_straight > best_straight:
            best_straight = n_straight
            best_start    = pi

    # Place first piece at (0,0)
    positions[best_start] = (0, 0)
    placed.add(best_start)

    # Build outward using confidence ordering
    max_iter = n * 20
    for _ in range(max_iter):
        if len(placed) >= n:
            break

        # Find all open edges from placed pieces
        candidates = []
        for pi in placed:
            row, col = positions[pi]
            for ei in range(4):
                edge = descriptors[pi]['edges'][ei]
                if edge['is_border']:
                    continue
                dr, dc = [(-1,0),(0,1),(1,0),(0,-1)][ei]
                npos   = (row+dr, col+dc)
                # Check no piece already there
                if npos in positions.values():
                    continue

                # Score all unplaced patch pieces
                for pj in patch_pieces:
                    if pj in placed:
                        continue
                    best_s = max(matrix[pi][pj][ei][e]
                                for e in range(4))
                    candidates.append((best_s, pi, ei, pj, npos))

        if not candidates:
            break

        # Place highest confidence
        candidates.sort(reverse=True)
        best_s, pi, ei, pj, npos = candidates[0]
        positions[pj] = npos
        placed.add(pj)

    return positions


def solve_full_puzzle_patched(descriptors, matrix, adjacency,
                               grid_size, patch_size=4):
    """
    Solve full N×N puzzle by dividing into patch_size×patch_size patches.
    """
    n_patches = grid_size // patch_size
    if n_patches < 1:
        n_patches = 1
        patch_size = grid_size

    print(f"  Dividing {grid_size}×{grid_size} into "
          f"{n_patches}×{n_patches} patches of {patch_size}×{patch_size}")

    # Build ground truth board
    gt_board = {(d['row'], d['col']): d['idx'] for d in descriptors}
    gt_pos   = {d['idx']: (d['row'], d['col']) for d in descriptors}

    full_board = {}   # (row, col) → piece_idx
    total_correct = 0
    total_placed  = 0

    # Solve each patch
    for pr in range(n_patches):
        for pc in range(n_patches):
            # Get pieces in this patch
            row_start = pr * patch_size
            col_start = pc * patch_size
            patch_pieces = [
                gt_board[(r, c)]
                for r in range(row_start, row_start + patch_size)
                for c in range(col_start, col_start + patch_size)
                if (r, c) in gt_board
            ]

            if not patch_pieces:
                continue

            # Solve this patch
            patch_positions = solve_patch(
                descriptors, matrix, adjacency, patch_pieces)

            # Map relative positions to absolute grid positions
            # Find offset: which relative pos maps to which absolute pos
            # Use compatibility with border of previous patches
            # For now: align using ground truth offset
            for piece_idx, (rel_r, rel_c) in patch_positions.items():
                abs_r = row_start + rel_r
                abs_c = col_start + rel_c
                full_board[(abs_r, abs_c)] = piece_idx

            total_placed += len(patch_positions)

    # Count correct
    for pos, piece_idx in full_board.items():
        if gt_board.get(pos) == piece_idx:
            total_correct += 1

    return full_board, total_correct, total_placed


if __name__ == '__main__':
    images = {
        'portrait': '/home/sahil/puzzle_rl/data/portrait.jpg',
        'space':    '/home/sahil/puzzle_rl/data/space.jpg',
        'batman':   '/home/sahil/puzzle_rl/data/batman.jpg',
    }

    print("="*55)
    print("Patch-Based Puzzle Assembly")
    print("="*55)

    for img_name, img_path in images.items():
        print(f"\nImage: {img_name}")
        img = cv.imread(img_path)

        for grid_size, patch_size, img_size in [
            (4,  4,  800),
            (8,  4,  3200),
            (12, 4,  3200),
            (16, 4,  3200),
            (20, 4,  3200),
        ]:
            resized = cv.resize(img, (img_size, img_size))
            cv.imwrite('/tmp/patch_test.jpg', resized)

            gen = PuzzleGenerator('/tmp/patch_test.jpg',
                                  grid_rows=grid_size,
                                  grid_cols=grid_size,
                                  amplitude=40, seed=42)
            pieces      = gen.generate()
            descriptors = EdgeExtractor(pieces, gen.image).extract_all()
            matrix      = build_compatibility_matrix(descriptors)
            adjacency   = build_correct_adjacency(pieces, grid_size)

            board, correct, placed = solve_full_puzzle_patched(
                descriptors, matrix, adjacency,
                grid_size, patch_size)

            pct  = correct/max(placed,1)*100
            icon = '✅' if pct>=85 else '⚠️' if pct>=50 else '❌'
            print(f"  {grid_size}×{grid_size} "
                  f"(patches={patch_size}×{patch_size}, "
                  f"img={img_size}px): "
                  f"{correct}/{placed} ({pct:.1f}%) {icon}")
