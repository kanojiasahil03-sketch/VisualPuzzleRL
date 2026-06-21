import numpy as np
import cv2 as cv
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor
from compatibility import build_compatibility_matrix
from stage2.train_pairwise import build_correct_adjacency


def get_straight_edges(desc):
    return [i for i, e in enumerate(desc['edges']) if e['is_border']]


def classify(desc):
    straights = get_straight_edges(desc)
    n = len(straights)
    if n == 2:
        s = set(straights)
        if s == {0, 3}: return 'TL'
        if s == {0, 1}: return 'TR'
        if s == {2, 3}: return 'BL'
        if s == {2, 1}: return 'BR'
    if n == 1:
        return 'B' + str(straights[0])
    return 'I'


def solve(descriptors, matrix, grid_size):
    n       = len(descriptors)
    placed  = set()
    board   = {}

    # Step 1 — classify
    corners  = {'TL': None, 'TR': None, 'BL': None, 'BR': None}
    borders  = {0: [], 1: [], 2: [], 3: []}
    interior = []

    for desc in descriptors:
        kind = classify(desc)
        idx  = desc['idx']
        if kind in corners:
            corners[kind] = idx
        elif kind.startswith('B') and len(kind) == 2:
            e = int(kind[1])
            borders[e].append(idx)
        else:
            interior.append(idx)

    print(f"    TL={corners['TL']} TR={corners['TR']} "
          f"BL={corners['BL']} BR={corners['BR']}")
    print(f"    Border top={len(borders[0])} right={len(borders[1])} "
          f"bottom={len(borders[2])} left={len(borders[3])}")
    print(f"    Interior={len(interior)}")

    # Step 2 — place corners
    for name, pos in [('TL',(0,0)),
                       ('TR',(0,grid_size-1)),
                       ('BL',(grid_size-1,0)),
                       ('BR',(grid_size-1,grid_size-1))]:
        if corners[name] is not None:
            board[pos] = corners[name]
            placed.add(corners[name])

    # Step 3 — top border
    for col in range(1, grid_size-1):
        lp = board.get((0, col-1))
        if lp is None: continue
        cands = [j for j in borders[0] if j not in placed]
        if not cands: break
        best_j = max(cands, key=lambda j: max(
            matrix[lp][j][1][e] for e in range(4)))
        board[(0, col)] = best_j
        placed.add(best_j)

    # Step 4 — bottom border
    for col in range(1, grid_size-1):
        lp = board.get((grid_size-1, col-1))
        if lp is None: continue
        cands = [j for j in borders[2] if j not in placed]
        if not cands: break
        best_j = max(cands, key=lambda j: max(
            matrix[lp][j][1][e] for e in range(4)))
        board[(grid_size-1, col)] = best_j
        placed.add(best_j)

    # Step 5 — left border
    for row in range(1, grid_size-1):
        tp = board.get((row-1, 0))
        if tp is None: continue
        cands = [j for j in borders[3] if j not in placed]
        if not cands: break
        best_j = max(cands, key=lambda j: max(
            matrix[tp][j][2][e] for e in range(4)))
        board[(row, 0)] = best_j
        placed.add(best_j)

    # Step 6 — right border
    for row in range(1, grid_size-1):
        tp = board.get((row-1, grid_size-1))
        if tp is None: continue
        cands = [j for j in borders[1] if j not in placed]
        if not cands: break
        best_j = max(cands, key=lambda j: max(
            matrix[tp][j][2][e] for e in range(4)))
        board[(row, grid_size-1)] = best_j
        placed.add(best_j)

    # Step 7 — interior row by row
    remaining = [j for j in range(n) if j not in placed]

    for row in range(1, grid_size-1):
        for col in range(1, grid_size-1):
            if (row, col) in board:
                continue
            if not remaining:
                break
            lp = board.get((row, col-1))
            tp = board.get((row-1, col))
            scores = {}
            for j in remaining:
                s = 0
                if lp is not None:
                    s += max(matrix[lp][j][1][e] for e in range(4))
                if tp is not None:
                    s += max(matrix[tp][j][2][e] for e in range(4))
                scores[j] = s
            best_j = max(scores, key=scores.get)
            board[(row, col)] = best_j
            placed.add(best_j)
            remaining.remove(best_j)

    return board


def evaluate(board, descriptors):
    gt = {(d['row'], d['col']): d['idx'] for d in descriptors}
    correct = sum(1 for pos, pi in board.items() if gt.get(pos) == pi)
    return correct, len(board)


if __name__ == '__main__':
    images = {
        'portrait': '/home/sahil/puzzle_rl/data/portrait.jpg',
        'space':    '/home/sahil/puzzle_rl/data/space.jpg',
        'batman':   '/home/sahil/puzzle_rl/data/batman.jpg',
    }

    print("=" * 55)
    print("Clean Solver — Zero Ground Truth")
    print("=" * 55)

    configs = [
        (3, 800), (4, 800), (5, 1600),
        (6, 3200), (7, 3200), (8, 3200),
    ]

    for img_name, img_path in images.items():
        print(f"\nImage: {img_name}")
        img = cv.imread(img_path)

        for grid_size, img_size in configs:
            resized = cv.resize(img, (img_size, img_size))
            cv.imwrite('/tmp/clean_test.jpg', resized)

            gen = PuzzleGenerator('/tmp/clean_test.jpg',
                                  grid_rows=grid_size,
                                  grid_cols=grid_size,
                                  amplitude=40, seed=42)
            pieces      = gen.generate()
            descriptors = EdgeExtractor(pieces, gen.image).extract_all()
            matrix      = build_compatibility_matrix(descriptors)

            board          = solve(descriptors, matrix, grid_size)
            correct, total = evaluate(board, descriptors)

            pct  = correct / max(total, 1) * 100
            icon = '✅' if pct >= 85 else '⚠️' if pct >= 50 else '❌'
            print(f"  {grid_size}x{grid_size} ({grid_size**2}p "
                  f"img={img_size}px): "
                  f"{correct}/{total} ({pct:.1f}%) {icon}")
