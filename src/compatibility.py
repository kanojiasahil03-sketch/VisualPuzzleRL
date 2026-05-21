"""
compatibility.py
Computes compatibility scores between puzzle piece edges.
Two adjacent pieces have edges that are mirror images.

Score = 0.5 * shape_score + 0.5 * colour_score
Range: 0.0 (no match) to 1.0 (perfect match)
"""

import numpy as np
import cv2 as cv


def shape_score(edge_a, edge_b, n_samples=50):
    """
    Measure how well two edges fit together geometrically.
    
    Key insight: fitting edges are mirror images.
    We compare only the Y deviations (perpendicular to edge direction)
    because that's where the wavy cut information lives.
    X values are always 0→1 by definition of normalisation.
    
    edge_a, edge_b: normalised edge arrays (n_samples x 2)
    Returns score 0.0 to 1.0
    """
    edge_a = np.array(edge_a)
    edge_b = np.array(edge_b)

    if edge_a.shape[0] == 0 or edge_b.shape[0] == 0:
        return 0.0

    from edge_extractor import resample_edge

    # Resample both to same length
    a_r = resample_edge(edge_a, n_samples)
    b_r = resample_edge(edge_b, n_samples)

    # Extract only Y deviations — this is the wavy cut signature
    y_a = a_r[:, 1]
    y_b = b_r[:, 1]

    # Fitting edges: y_a[i] ≈ -y_b[n-1-i]
    # i.e. mirror vertically AND reverse direction
    y_b_mirrored = -y_b[::-1]

    # Measure similarity of Y profiles
    # 1. Direct difference
    diff = np.mean(np.abs(y_a - y_b_mirrored))

    # 2. Correlation (shape similarity regardless of scale)
    if np.std(y_a) > 1e-6 and np.std(y_b_mirrored) > 1e-6:
        corr = np.corrcoef(y_a, y_b_mirrored)[0, 1]
        corr = max(0, corr)  # clip negative correlations to 0
    else:
        corr = 0.5  # straight edge — neutral score

    # Combined: high correlation + low difference = good match
    diff_score = 1.0 / (1.0 + diff * 20)
    score = 0.5 * corr + 0.5 * diff_score

    return float(score)



def colour_score(strip_a, strip_b):
    """
    Measure how well two edges match by colour.
    Adjacent pieces share pixels along their boundary —
    colours should match.

    strip_a, strip_b: pixel arrays (N x 3) BGR
    Returns score 0.0 to 1.0
    """
    strip_a = np.array(strip_a, dtype=np.float32)
    strip_b = np.array(strip_b, dtype=np.float32)

    if strip_a.size == 0 or strip_b.size == 0:
        return 0.0

    # Convert to Lab colour space for perceptual comparison
    def to_hist(strip):
        pixels = strip.reshape(-1, 1, 3).astype(np.uint8)
        lab = cv.cvtColor(pixels, cv.COLOR_BGR2Lab)
        lab_flat = lab.reshape(-1, 3).astype(np.float32)

        # Compute mean and std of each channel
        mean = np.mean(lab_flat, axis=0)
        std  = np.std(lab_flat, axis=0)
        return mean, std

    mean_a, std_a = to_hist(strip_a)
    mean_b, std_b = to_hist(strip_b)

    # Compare means — adjacent pieces should have similar colours
    mean_diff = np.linalg.norm(mean_a - mean_b)
    score = 1.0 / (1.0 + mean_diff / 30.0)

    return float(score)


def compatibility_score(edge_a_desc, edge_b_desc,
                         shape_weight=0.5, colour_weight=0.5):
    """
    Combined compatibility score between two edges.

    edge_a_desc, edge_b_desc: edge descriptor dicts from EdgeExtractor
    Returns combined score 0.0 to 1.0
    """
    # Border edges cannot match interior edges
    # Two border edges cannot match each other
    if edge_a_desc['is_border'] or edge_b_desc['is_border']:
        return 0.0

    s_score = shape_score(
        edge_a_desc['normalised'],
        edge_b_desc['normalised']
    )

    c_score = colour_score(
        edge_a_desc['colour_strip'],
        edge_b_desc['colour_strip']
    )

    combined = shape_weight * s_score + colour_weight * c_score
    return float(combined)


def build_compatibility_matrix(descriptors):
    """
    Build full compatibility matrix for all piece-edge pairs.

    Returns matrix of shape (n_pieces, n_pieces, 4, 4)
    matrix[i][j][e1][e2] = score of piece i edge e1 with piece j edge e2

    Also returns best_matches: for each piece-edge, the top 3 candidates.
    """
    n = len(descriptors)
    matrix = np.zeros((n, n, 4, 4), dtype=np.float32)

    print(f"Building compatibility matrix ({n}x{n}x4x4)...")

    for i in range(n):
        for j in range(n):
            if i == j:
                continue  # piece can't match itself
            for e1 in range(4):
                for e2 in range(4):
                    edge_a = descriptors[i]['edges'][e1]
                    edge_b = descriptors[j]['edges'][e2]
                    score  = compatibility_score(edge_a, edge_b)
                    matrix[i][j][e1][e2] = score

    print("Matrix built.")
    return matrix


def get_best_matches(matrix, piece_idx, edge_idx, top_k=3):
    """
    Get top-k matching piece-edge pairs for a given piece-edge.
    Returns list of (score, piece_idx, edge_idx) sorted by score.
    """
    n = matrix.shape[0]
    candidates = []

    for j in range(n):
        if j == piece_idx:
            continue
        for e2 in range(4):
            score = matrix[piece_idx][j][edge_idx][e2]
            if score > 0:
                candidates.append((score, j, e2))

    candidates.sort(reverse=True)
    return candidates[:top_k]


def visualise_compatibility(descriptors, matrix, output_path=None):
    """
    Print compatibility matrix summary.
    Shows best match for each interior edge.
    """
    n = len(descriptors)
    edge_names = ['top', 'right', 'bottom', 'left']

    # Expected matches (ground truth from grid)
    # edge top of piece (row,col) should match bottom of (row-1,col)
    # edge left of piece (row,col) should match right of (row,col-1)
    expected = {
        (0, 1): (2, 0),  # piece 0 top ← piece ?
        # etc — computed dynamically
    }

    print("\n=== Compatibility Matrix Analysis ===")
    print(f"{'Piece':<8} {'Edge':<8} {'Best Match':<15} {'Score':<8} {'Correct?'}")
    print("-" * 60)

    correct = 0
    total   = 0

    for desc in descriptors:
        i   = desc['idx']
        row = desc['row']
        col = desc['col']

        for e1, edge in enumerate(desc['edges']):
            if edge['is_border']:
                continue

            total += 1
            matches = get_best_matches(matrix, i, e1, top_k=1)

            if not matches:
                continue

            best_score, best_j, best_e2 = matches[0]
            best_desc = descriptors[best_j]

            # Check if this is the correct match
            is_correct = False
            if e1 == 0 and row > 0:  # top edge → should match piece above
                correct_j = (row-1) * 3 + col
                is_correct = (best_j == correct_j and best_e2 == 2)
            elif e1 == 1:  # right edge → should match piece to right
                correct_j = row * 3 + col + 1
                is_correct = (best_j == correct_j and best_e2 == 3)
            elif e1 == 2 and row < 2:  # bottom edge → piece below
                correct_j = (row+1) * 3 + col
                is_correct = (best_j == correct_j and best_e2 == 0)
            elif e1 == 3 and col > 0:  # left edge → piece to left
                correct_j = row * 3 + col - 1
                is_correct = (best_j == correct_j and best_e2 == 1)

            if is_correct:
                correct += 1

            icon = "✅" if is_correct else "❌"
            print(f"P{i:<6} {edge_names[e1]:<8} "
                  f"P{best_j} {edge_names[best_e2]:<10} "
                  f"{best_score:.3f}   {icon}")

    print(f"\nEdge matching accuracy: {correct}/{total} "
          f"({100*correct/max(total,1):.1f}%)")
    return correct, total


if __name__ == '__main__':
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from puzzle_generator import PuzzleGenerator
    from edge_extractor import EdgeExtractor
    import numpy as np
    import cv2 as cv

    # Generate test puzzle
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

    matrix = build_compatibility_matrix(descriptors)

    print(f"\nMatrix shape: {matrix.shape}")
    print(f"Max score: {matrix.max():.3f}")
    print(f"Mean non-zero score: {matrix[matrix>0].mean():.3f}")

    visualise_compatibility(descriptors, matrix)