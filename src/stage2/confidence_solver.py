"""
confidence_solver.py
Confidence-ordered assembly — place highest scoring connections first.
Avoids snowball failures by never committing to uncertain placements early.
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

EDGE_IDX  = {'top':0,'right':1,'bottom':2,'left':3}
OPPOSITE  = {0:2, 1:3, 2:0, 3:1}  # top↔bottom, right↔left
EDGE_NAME = {0:'top',1:'right',2:'bottom',3:'left'}

def solve_confidence(descriptors, matrix, adjacency, grid_size):
    n = len(descriptors)
    placed   = set()
    board    = {}   # (row,col) → piece_idx
    reverse  = {}   # piece_idx → (row,col)

    # ── Step 1: Place corners ─────────────────────────────────
    corner_pos = {
        'TOP-LEFT':     (0,0),
        'TOP-RIGHT':    (0,grid_size-1),
        'BOTTOM-LEFT':  (grid_size-1,0),
        'BOTTOM-RIGHT': (grid_size-1,grid_size-1),
    }
    for desc in descriptors:
        kind = classify_piece(desc)
        if kind in corner_pos:
            pos = corner_pos[kind]
            board[pos]           = desc['idx']
            reverse[desc['idx']] = pos
            placed.add(desc['idx'])

    # ── Step 2: Build all candidate connections ───────────────
    # For each placed piece's open edge, find best unplaced match
    def get_open_edges():
        """All (piece_i, edge_i, row, col) for placed pieces with open edges."""
        open_list = []
        for pos, pi in board.items():
            row, col = pos
            for ei in range(4):
                edge = descriptors[pi]['edges'][ei]
                if edge['is_border']:
                    continue
                # Check neighbour position
                dr, dc = [(-1,0),(0,1),(1,0),(0,-1)][ei]
                npos = (row+dr, col+dc)
                if npos not in board:  # neighbour not yet placed
                    open_list.append((pi, ei, row, col))
        return open_list

    # ── Step 3: Confidence-ordered placement ─────────────────
    max_iterations = n * 10
    iteration = 0

    while len(placed) < n and iteration < max_iterations:
        iteration += 1
        open_edges = get_open_edges()
        if not open_edges:
            break

        # For each open edge, find best unplaced candidate
        candidates = []
        for pi, ei, row, col in open_edges:
            dr, dc = [(-1,0),(0,1),(1,0),(0,-1)][ei]
            npos   = (row+dr, col+dc)

            # Check position is within grid
            nr, nc = npos
            if not (0 <= nr < grid_size and 0 <= nc < grid_size):
                continue

            for j in range(n):
                if j in placed:
                    continue
                # Check piece j is right type for this position
                j_kind = classify_piece(descriptors[j])
                needed = _position_type(nr, nc, grid_size)
                if not _type_compatible(j_kind, needed):
                    continue

                best_s = max(matrix[pi][j][ei][e] for e in range(4))
                best_e = max(range(4), key=lambda e: matrix[pi][j][ei][e])
                candidates.append((best_s, pi, ei, j, best_e, npos))

        if not candidates:
            break

        # Sort by confidence — highest first
        candidates.sort(reverse=True)

        # Place the single highest-confidence connection
        best_s, pi, ei, j, ej, npos = candidates[0]
        board[npos]   = j
        reverse[j]    = npos
        placed.add(j)

    # ── Count correct ─────────────────────────────────────────
    gt = {(d['row'],d['col']): d['idx'] for d in descriptors}
    correct = sum(1 for pos,pi in board.items() if gt.get(pos)==pi)
    return board, correct, len(board), placed


def _position_type(row, col, g):
    """What type of piece should go at (row,col)?"""
    is_top    = row == 0
    is_bot    = row == g-1
    is_left   = col == 0
    is_right  = col == g-1
    if is_top and is_left:   return 'TOP-LEFT'
    if is_top and is_right:  return 'TOP-RIGHT'
    if is_bot and is_left:   return 'BOTTOM-LEFT'
    if is_bot and is_right:  return 'BOTTOM-RIGHT'
    if is_top:               return 'BORDER-TOP'
    if is_bot:               return 'BORDER-BOTTOM'
    if is_left:              return 'BORDER-LEFT'
    if is_right:             return 'BORDER-RIGHT'
    return 'INTERIOR'


def _type_compatible(piece_kind, position_type):
    """Can this piece type go in this position?"""
    # Corners must match exactly
    if position_type in ['TOP-LEFT','TOP-RIGHT','BOTTOM-LEFT','BOTTOM-RIGHT']:
        return piece_kind == position_type
    # Border positions need border pieces
    if 'BORDER' in position_type:
        return 'BORDER' in piece_kind
    # Interior positions need interior pieces
    return piece_kind == 'INTERIOR'


if __name__ == '__main__':
    images = {
        'portrait': '/home/sahil/puzzle_rl/data/portrait.jpg',
        'space':    '/home/sahil/puzzle_rl/data/space.jpg',
        'batman':   '/home/sahil/puzzle_rl/data/batman.jpg',
    }
    grids = [3, 4, 5, 6, 7, 8, 10]

    print("="*55)
    print("Confidence-Ordered Assembly")
    print("Places highest-confidence connections first")
    print("="*55)

    for img_name, img_path in images.items():
        print(f"\nImage: {img_name}")
        img = cv.imread(img_path)
        img = cv.resize(img, (800,800))

        for g in grids:
            cv.imwrite('/tmp/conf_test.jpg', img)
            gen = PuzzleGenerator('/tmp/conf_test.jpg',
                                  grid_rows=g, grid_cols=g,
                                  amplitude=40, seed=42)
            pieces      = gen.generate()
            descriptors = EdgeExtractor(pieces, gen.image).extract_all()
            matrix      = build_compatibility_matrix(descriptors)
            adjacency   = build_correct_adjacency(pieces, g)

            board, correct, total, placed = solve_confidence(
                descriptors, matrix, adjacency, g)

            pct  = correct/max(total,1)*100
            icon = '✅' if pct>=85 else '⚠️' if pct>=50 else '❌'
            print(f"  {g}x{g} ({g**2:3d}p): {correct}/{total} "
                  f"({pct:.1f}%) {icon}")
