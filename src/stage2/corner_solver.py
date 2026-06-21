"""
corner_solver.py
Stage 2 — Human-like puzzle assembly.

Algorithm:
1. Detect and place 4 corner pieces
2. Build borders connecting corners (left→right top, then sides, then bottom)
3. Fill interior row by row using compatibility scores
4. Uses PPO only where needed — greedy for high-confidence, PPO for ambiguous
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


def classify_piece(desc):
    """Classify piece as corner/border/interior and identify position."""
    borders = [e['name'] for e in desc['edges'] if e['is_border']]
    if len(borders) == 2:
        if 'top' in borders and 'left' in borders:    return 'TOP-LEFT'
        if 'top' in borders and 'right' in borders:   return 'TOP-RIGHT'
        if 'bottom' in borders and 'left' in borders: return 'BOTTOM-LEFT'
        if 'bottom' in borders and 'right' in borders: return 'BOTTOM-RIGHT'
    elif len(borders) == 1:
        return f'BORDER-{borders[0].upper()}'
    return 'INTERIOR'


def colour_variety(desc):
    """How colour-varied is this piece — used to pick best starting corner."""
    strip = []
    for edge in desc['edges']:
        strip.extend(edge['colour_strip'])
    if not strip:
        return 0
    pixels = np.array(strip, dtype=np.float32).reshape(-1, 3)
    return float(np.std(pixels))


def best_match(piece_idx, edge_idx, matrix, descriptors,
               placed, top_k=1):
    """
    Find best unplaced piece for this edge using compatibility score.
    Returns (best_piece_idx, best_edge_idx, score)
    """
    scores = []
    for j in range(len(descriptors)):
        if j in placed:
            continue
        for e in range(4):
            s = matrix[piece_idx][j][edge_idx][e]
            scores.append((s, j, e))
    scores.sort(reverse=True)
    if not scores:
        return None, None, 0
    s, j, e = scores[0]
    return j, e, s


def solve_puzzle(descriptors, matrix, adjacency, grid_size):
    """
    Solve puzzle using corner-first human-like strategy.
    Returns: board dict {(row,col): piece_idx}, correct count, total connections
    """
    n = len(descriptors)
    placed = set()
    board  = {}   # (row, col) → piece_idx
    connections = {}  # (piece_idx, edge_idx) → (piece_idx, edge_idx)

    EDGE_IDX = {'top': 0, 'right': 1, 'bottom': 2, 'left': 3}
    EDGE_NAME = {0: 'top', 1: 'right', 2: 'bottom', 3: 'left'}

    # ── Step 1: Classify all pieces ─────────────────────────
    corners  = {}
    borders  = {'top': [], 'bottom': [], 'left': [], 'right': []}
    interior = []

    for desc in descriptors:
        kind = classify_piece(desc)
        idx  = desc['idx']
        if kind in ['TOP-LEFT','TOP-RIGHT','BOTTOM-LEFT','BOTTOM-RIGHT']:
            corners[kind] = idx
        elif kind == 'BORDER-TOP':    borders['top'].append(idx)
        elif kind == 'BORDER-BOTTOM': borders['bottom'].append(idx)
        elif kind == 'BORDER-LEFT':   borders['left'].append(idx)
        elif kind == 'BORDER-RIGHT':  borders['right'].append(idx)
        else: interior.append(idx)

    # ── Step 2: Place corners ────────────────────────────────
    corner_positions = {
        'TOP-LEFT':     (0, 0),
        'TOP-RIGHT':    (0, grid_size-1),
        'BOTTOM-LEFT':  (grid_size-1, 0),
        'BOTTOM-RIGHT': (grid_size-1, grid_size-1),
    }

    for corner_name, pos in corner_positions.items():
        if corner_name in corners:
            piece_idx = corners[corner_name]
            board[pos] = piece_idx
            placed.add(piece_idx)

    print(f"  Corners placed: {len(placed)}/4")

    # ── Step 3: Build top border (left→right) ────────────────
    for col in range(1, grid_size-1):
        left_piece = board.get((0, col-1))
        if left_piece is None:
            continue
        # Find best match for right edge of left_piece
        j, e, score = best_match(left_piece, EDGE_IDX['right'],
                                  matrix, descriptors, placed)
        if j is not None:
            board[(0, col)] = j
            placed.add(j)
            connections[(left_piece, EDGE_IDX['right'])] = (j, e)
            connections[(j, e)] = (left_piece, EDGE_IDX['right'])

    print(f"  Top border placed: {len(placed)}")

    # ── Step 4: Build bottom border (left→right) ─────────────
    for col in range(1, grid_size-1):
        left_piece = board.get((grid_size-1, col-1))
        if left_piece is None:
            continue
        j, e, score = best_match(left_piece, EDGE_IDX['right'],
                                  matrix, descriptors, placed)
        if j is not None:
            board[(grid_size-1, col)] = j
            placed.add(j)
            connections[(left_piece, EDGE_IDX['right'])] = (j, e)
            connections[(j, e)] = (left_piece, EDGE_IDX['right'])

    print(f"  Bottom border placed: {len(placed)}")

    # ── Step 5: Build left border (top→bottom) ───────────────
    for row in range(1, grid_size-1):
        top_piece = board.get((row-1, 0))
        if top_piece is None:
            continue
        j, e, score = best_match(top_piece, EDGE_IDX['bottom'],
                                  matrix, descriptors, placed)
        if j is not None:
            board[(row, 0)] = j
            placed.add(j)
            connections[(top_piece, EDGE_IDX['bottom'])] = (j, e)
            connections[(j, e)] = (top_piece, EDGE_IDX['bottom'])

    print(f"  Left border placed: {len(placed)}")

    # ── Step 6: Build right border (top→bottom) ──────────────
    for row in range(1, grid_size-1):
        top_piece = board.get((row-1, grid_size-1))
        if top_piece is None:
            continue
        j, e, score = best_match(top_piece, EDGE_IDX['bottom'],
                                  matrix, descriptors, placed)
        if j is not None:
            board[(row, grid_size-1)] = j
            placed.add(j)
            connections[(top_piece, EDGE_IDX['bottom'])] = (j, e)
            connections[(j, e)] = (top_piece, EDGE_IDX['bottom'])

    print(f"  Right border placed: {len(placed)}")

    # ── Step 7: Fill interior row by row ─────────────────────
    for row in range(1, grid_size-1):
        for col in range(1, grid_size-1):
            if (row, col) in board:
                continue

            # Use left neighbour's right edge as primary signal
            left_piece = board.get((row, col-1))
            top_piece  = board.get((row-1, col))

            candidates = {}

            if left_piece is not None:
                for j in range(n):
                    if j in placed: continue
                    for e in range(4):
                        s = matrix[left_piece][j][EDGE_IDX['right']][e]
                        candidates[j] = max(candidates.get(j, 0), s)

            if top_piece is not None:
                for j in range(n):
                    if j in placed: continue
                    for e in range(4):
                        s = matrix[top_piece][j][EDGE_IDX['bottom']][e]
                        candidates[j] = max(candidates.get(j, 0),
                                            candidates.get(j, 0) * 0.5 + s * 0.5)

            if not candidates:
                continue

            best_j = max(candidates, key=candidates.get)
            # Find best edge of best_j
            best_e = 0
            best_s = -1
            if left_piece is not None:
                for e in range(4):
                    s = matrix[left_piece][best_j][EDGE_IDX['right']][e]
                    if s > best_s:
                        best_s = s
                        best_e = e

            board[(row, col)] = best_j
            placed.add(best_j)
            if left_piece is not None:
                connections[(left_piece, EDGE_IDX['right'])] = (best_j, best_e)
                connections[(best_j, best_e)] = (left_piece, EDGE_IDX['right'])

    print(f"  Interior filled: {len(placed)}/{n} pieces placed")

    # ── Count correct placements ──────────────────────────────
    correct = 0
    total   = 0
    for (pi, ei), (pj, ej) in connections.items():
        total += 1
        if adjacency.get((pi, ei)) == (pj, ej):
            correct += 1

    return board, correct, total, placed


if __name__ == '__main__':
    import cv2 as cv

    img = cv.imread('/home/sahil/puzzle_rl/data/portrait.jpg')
    img = cv.resize(img, (800, 800))

    print("="*50)
    print("Corner-First Puzzle Solver")
    print("="*50)

    results = {}
    for grid_size in [3, 4, 5, 6, 7, 8, 10]:
        print(f"\n{grid_size}x{grid_size} ({grid_size**2} pieces):")
        cv.imwrite('/tmp/solver_test.jpg', img)

        gen = PuzzleGenerator('/tmp/solver_test.jpg',
                              grid_rows=grid_size,
                              grid_cols=grid_size,
                              amplitude=40, seed=42)
        pieces      = gen.generate()
        descriptors = EdgeExtractor(pieces, gen.image).extract_all()
        matrix      = build_compatibility_matrix(descriptors)
        adjacency   = build_correct_adjacency(pieces, grid_size)

        board, correct, total, placed = solve_puzzle(
            descriptors, matrix, adjacency, grid_size)

        pct = correct/max(total,1)*100
        icon = '✅' if pct>=85 else '⚠️' if pct>=50 else '❌'
        results[grid_size] = pct
        print(f"  Result: {correct}/{total} correct ({pct:.1f}%) {icon}")
        print(f"  Pieces placed: {len(placed)}/{grid_size**2}")

    print("\n=== SUMMARY ===")
    for g, pct in results.items():
        icon = '✅' if pct>=85 else '⚠️' if pct>=50 else '❌'
        print(f"{g}x{g} ({g**2:3d}p): {pct:.1f}% {icon}")
