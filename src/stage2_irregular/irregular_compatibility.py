"""
irregular_compatibility.py
Compatibility scoring between edges of irregular puzzle pieces.
Adapts Stage 1's shape+colour formula (interim report Eq. 1-3) to
variable edge counts and lengths.
"""
import numpy as np


def shape_score(edge_a, edge_b):
    """
    Two edges fit together if they are vertical mirror images.
    edge_a, edge_b: normalized shape curves (n_samples, 2) -- (x, y)
    Following interim report Eq. 1: mirror y-deviation correlation
    + reversed point-wise distance.
    """
    ya = edge_a['shape'][:, 1]
    yb = edge_b['shape'][:, 1]
    yb_rev = yb[::-1]

    # Pearson correlation between yA and -yB_reversed
    if np.std(ya) < 1e-8 or np.std(yb_rev) < 1e-8:
        corr = 0.0
    else:
        corr = np.corrcoef(ya, -yb_rev)[0, 1]
        if np.isnan(corr):
            corr = 0.0

    # Mean point-wise distance after mirroring
    xa, ya_full = edge_a['shape'][:, 0], edge_a['shape'][:, 1]
    xb_rev = edge_b['shape'][::-1, 0]
    yb_rev_full = -edge_b['shape'][::-1, 1]
    dist = np.mean(np.sqrt((xa - xb_rev)**2 + (ya_full - yb_rev_full)**2))

    score = 0.5 * (0.5 * (corr + 1)) + 0.5 * (1 / (1 + 20 * dist))
    return float(np.clip(score, 0, 1))


def colour_score(edge_a, edge_b):
    """Colour continuity: similar Lab colour => high score (Eq. 2)."""
    ca, cb = edge_a['colour'], edge_b['colour']
    dist = np.linalg.norm(ca - cb)
    return float(1 / (1 + dist / 30))


def length_score(edge_a, edge_b, tolerance=0.3):
    """
    Edges that connect must have similar physical length.
    Returns 1.0 if lengths match closely, decreasing for mismatches.
    This is NEW vs Stage 1 (which had fixed-length grid edges).
    """
    la, lb = edge_a['length'], edge_b['length']
    if la < 1e-6 or lb < 1e-6:
        return 0.0
    ratio = min(la, lb) / max(la, lb)
    return float(ratio)


def edge_compatibility(edge_a, edge_b,
                       w_shape=0.4, w_colour=0.3, w_length=0.3):
    """
    Combined compatibility score for two edges.
    Weights sum to 1.0. Length score is included because, unlike
    Stage 1's fixed grid, irregular edges vary in length and only
    similarly-sized edges can physically connect.
    """
    s = shape_score(edge_a, edge_b)
    c = colour_score(edge_a, edge_b)
    l = length_score(edge_a, edge_b)
    return w_shape * s + w_colour * c + w_length * l


def build_compatibility_matrix(descriptors, max_edges=10):
    """
    descriptors: dict piece_idx -> list of edge descriptors (variable length)
    Returns:
        matrix: (n_pieces, n_pieces, max_edges, max_edges) float32,
                padded with -1 for invalid (out-of-range) edge indices
        piece_ids: sorted list of piece indices (matrix row/col order)
    """
    piece_ids = sorted(descriptors.keys())
    n = len(piece_ids)
    matrix = np.full((n, n, max_edges, max_edges), -1.0, dtype=np.float32)

    for i, pa in enumerate(piece_ids):
        edges_a = descriptors[pa]
        for j, pb in enumerate(piece_ids):
            if pa == pb:
                continue
            edges_b = descriptors[pb]
            for ea_idx, edge_a in enumerate(edges_a):
                if ea_idx >= max_edges:
                    break
                for eb_idx, edge_b in enumerate(edges_b):
                    if eb_idx >= max_edges:
                        break
                    matrix[i, j, ea_idx, eb_idx] = edge_compatibility(edge_a, edge_b)

    return matrix, piece_ids
