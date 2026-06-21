"""
corner_solver_v2.py
Improved corner-first solver using both left AND top neighbour scores.
Combined score = 0.6 * left_score + 0.4 * top_score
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
from stage2.corner_solver import classify_piece, colour_variety


EDGE_IDX = {'top': 0, 'right': 1, 'bottom': 2, 'left': 3}


def combined_score(piece_j, left_piece, top_piece, matrix):
    """
    Score piece_j using both left and top neighbours.
    Higher weight on left (primary direction of assembly).
    """
    left_score = 0
    top_score  = 0

    if left_piece is not None:
        left_score = max(matrix[left_piece][piece_j][EDGE_IDX['right']][e]
                        for e in range(4))

    if top_piece is not None:
        top_score = max(matrix[top_piece][piece_j][EDGE_IDX['bottom']][e]
                       for e in range(4))

    if left_piece is not None and top_piece is not None:
        return 0.6 * left_score + 0.4 * top_score
    elif left_piece is not None:
        return left_score
    elif top_piece is not None:
        return top_score
    return 0


def best_edge_idx(anchor_piece, anchor_edge, piece_j, matrix):
    """Find best matching edge of piece_j for given anchor edge."""
    best_e = 0
    best_s = -1
    for e in range(4):
        s = matrix[anchor_piece][piece_j][anchor_edge][e]
        if s > best_s:
            best_s = s
            best_e = e
    return best_e, best_s


def solve_puzzle_v2(descriptors, matrix, adjacency, grid_size):
    n = len(descriptors)
    placed = set()
    board  = {}
    connections = {}

    # ── Classify pieces ──────────────────────────────────────
    corners = {}
    for desc in descriptors:
        kind = classify_piece(desc)
        idx  = desc['idx']
        if kind in ['TOP-LEFT','TOP-RIGHT','BOTTOM-LEFT','BOTTOM-RIGHT']:
            corners[kind] = idx

    # ── Place 4 corners ──────────────────────────────────────
    corner_positions = {
        'TOP-LEFT':     (0, 0),
        'TOP-RIGHT':    (0, grid_size-1),
        'BOTTOM-LEFT':  (grid_size-1, 0),
        'BOTTOM-RIGHT': (grid_size-1, grid_size-1),
    }
    for name, pos in corner_positions.items():
        if name in corners:
            board[pos] = corners[name]
            placed.add(corners[name])

    # ── Build top border left→right ──────────────────────────
    for col in range(1, grid_size-1):
        left = board.get((0, col-1))
        if left is None: continue
        scores = {}
        for j in range(n):
            if j in placed: continue
            scores[j] = max(matrix[left][j][EDGE_IDX['right']][e]
                           for e in range(4))
        if scores:
            best_j = max(scores, key=scores.get)
            board[(0, col)] = best_j
            placed.add(best_j)

    # ── Build left border top→bottom ─────────────────────────
    for row in range(1, grid_size-1):
        top = board.get((row-1, 0))
        if top is None: continue
        scores = {}
        for j in range(n):
            if j in placed: continue
            scores[j] = max(matrix[top][j][EDGE_IDX['bottom']][e]
                           for e in range(4))
        if scores:
            best_j = max(scores, key=scores.get)
            board[(row, 0)] = best_j
            placed.add(best_j)

    # ── Build right border top→bottom ────────────────────────
    for row in range(1, grid_size-1):
        top = board.get((row-1, grid_size-1))
        if top is None: continue
        scores = {}
        for j in range(n):
            if j in placed: continue
            scores[j] = max(matrix[top][j][EDGE_IDX['bottom']][e]
                           for e in range(4))
        if scores:
            best_j = max(scores, key=scores.get)
            board[(row, grid_size-1)] = best_j
            placed.add(best_j)

    # ── Build bottom border left→right ───────────────────────
    for col in range(1, grid_size-1):
        left = board.get((grid_size-1, col-1))
        if left is None: continue
        scores = {}
        for j in range(n):
            if j in placed: continue
            scores[j] = max(matrix[left][j][EDGE_IDX['right']][e]
                           for e in range(4))
        if scores:
            best_j = max(scores, key=scores.get)
            board[(grid_size-1, col)] = best_j
            placed.add(best_j)

    # ── Fill interior using BOTH left+top scores ─────────────
    # Do multiple passes to handle cases where neighbours
    # are not yet placed
    for pass_num in range(grid_size):
        for row in range(1, grid_size-1):
            for col in range(1, grid_size-1):
                if (row, col) in board:
                    continue

                left_piece = board.get((row, col-1))
                top_piece  = board.get((row-1, col))

                if left_piece is None and top_piece is None:
                    continue

                scores = {}
                for j in range(n):
                    if j in placed: continue
                    scores[j] = combined_score(
                        j, left_piece, top_piece, matrix)

                if not scores:
                    continue

                best_j = max(scores, key=scores.get)
                board[(row, col)] = best_j
                placed.add(best_j)

    # ── Count correct ─────────────────────────────────────────
    gt_board = {(d['row'],d['col']): d['idx'] for d in descriptors}
    correct  = sum(1 for pos, pi in board.items()
                   if gt_board.get(pos) == pi)
    total    = len(board)

    return board, correct, total, placed


if __name__ == '__main__':
    img = cv.imread('/home/sahil/puzzle_rl/data/portrait.jpg')
    img = cv.resize(img, (800, 800))

    print("="*50)
    print("Corner-First Solver v2 (left+top combined score)")
    print("="*50)

    images = {
        'portrait': '/home/sahil/puzzle_rl/data/portrait.jpg',
        'space':    '/home/sahil/puzzle_rl/data/space.jpg',
        'batman':   '/home/sahil/puzzle_rl/data/batman.jpg',
    }

    grids = [3, 4, 5, 6, 7, 8, 10]

    for img_name, img_path in images.items():
        print(f"\nImage: {img_name}")
        img = cv.imread(img_path)
        img = cv.resize(img, (800, 800))

        for grid_size in grids:
            cv.imwrite('/tmp/v2_test.jpg', img)
            gen = PuzzleGenerator('/tmp/v2_test.jpg',
                                  grid_rows=grid_size,
                                  grid_cols=grid_size,
                                  amplitude=40, seed=42)
            pieces      = gen.generate()
            descriptors = EdgeExtractor(pieces, gen.image).extract_all()
            matrix      = build_compatibility_matrix(descriptors)
            adjacency   = build_correct_adjacency(pieces, grid_size)

            board, correct, total, placed = solve_puzzle_v2(
                descriptors, matrix, adjacency, grid_size)

            pct  = correct/max(total,1)*100
            icon = '✅' if pct>=85 else '⚠️' if pct>=50 else '❌'
            print(f"  {grid_size}x{grid_size} ({grid_size**2:3d}p): "
                  f"{correct}/{total} ({pct:.1f}%) {icon}")
