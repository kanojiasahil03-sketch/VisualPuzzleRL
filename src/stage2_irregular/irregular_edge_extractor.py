"""
irregular_edge_extractor.py
Extracts normalized shape + colour descriptors for edges of irregular
(variable-edge-count) puzzle pieces.
"""
import numpy as np
import cv2 as cv


def normalize_edge(points, n_samples=50):
    """
    Normalize an edge curve:
    1. Translate so start point = origin
    2. Rotate so start->end direction aligns with x-axis
    3. Scale so length = 1
    4. Resample to n_samples points
    Returns array of shape (n_samples, 2) -- normalized (x, y)
    """
    pts = np.array(points, dtype=float)
    start, end = pts[0], pts[-1]

    # Translate
    pts = pts - start
    end_t = end - start

    # Rotate
    angle = np.arctan2(end_t[1], end_t[0])
    cos_a, sin_a = np.cos(-angle), np.sin(-angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    pts = pts @ rot.T

    # Scale
    length = np.linalg.norm(pts[-1])
    if length < 1e-6:
        length = 1.0
    pts = pts / length

    # Resample to n_samples uniformly along arc length
    distances = np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
    distances = np.insert(distances, 0, 0)
    total = distances[-1] if distances[-1] > 0 else 1.0
    target = np.linspace(0, total, n_samples)
    x_interp = np.interp(target, distances, pts[:, 0])
    y_interp = np.interp(target, distances, pts[:, 1])
    return np.stack([x_interp, y_interp], axis=1).astype(np.float32)


def sample_edge_colour(image, points, strip_width=5, n_samples=20):
    """
    Sample mean Lab colour along a strip on the INSIDE of the edge
    (offset perpendicular into the piece).
    Returns mean Lab colour (3,) as float32.
    """
    pts = np.array(points, dtype=float)
    H, W = image.shape[:2]
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB)

    samples = []
    n = len(pts)
    idxs = np.linspace(0, n-1, n_samples).astype(int)
    for i in idxs:
        p = pts[i]
        # local tangent direction
        i2 = min(i+1, n-1)
        i1 = max(i-1, 0)
        tangent = pts[i2] - pts[i1]
        norm = np.linalg.norm(tangent)
        if norm < 1e-6:
            continue
        tangent /= norm
        # perpendicular (rotate 90deg)
        perp = np.array([-tangent[1], tangent[0]])
        # sample a small offset inward (try both directions, pick one inside bounds)
        for sign in [1, -1]:
            off = p + perp * strip_width * sign
            x, y = int(round(off[0])), int(round(off[1]))
            if 0 <= x < W and 0 <= y < H:
                samples.append(lab[y, x].astype(np.float32))
                break

    if not samples:
        return np.array([0, 0, 0], dtype=np.float32)
    return np.mean(samples, axis=0)


class IrregularEdgeExtractor:
    def __init__(self, generator, n_shape_samples=50, n_colour_samples=20,
                 colour_strip_width=5):
        self.gen = generator
        self.n_shape_samples = n_shape_samples
        self.n_colour_samples = n_colour_samples
        self.colour_strip_width = colour_strip_width

    def extract_all(self):
        """
        For each piece, compute descriptors for each edge.
        Returns: dict piece_idx -> list of edge descriptors
            each descriptor = {
                'edge_idx': int,
                'shape': (n_shape_samples, 2) normalized curve,
                'colour': (3,) mean Lab,
                'length': float (original pixel length),
            }
        """
        descriptors = {}
        for p in self.gen.pieces:
            piece_descs = []
            for edge in p['edges']:
                pts = edge['points']
                shape = normalize_edge(pts, self.n_shape_samples)
                colour = sample_edge_colour(self.gen.image, pts,
                                            self.colour_strip_width,
                                            self.n_colour_samples)
                length = np.linalg.norm(pts[-1] - pts[0])
                piece_descs.append({
                    'edge_idx': edge['edge_idx'],
                    'shape': shape,
                    'colour': colour,
                    'length': length,
                })
            descriptors[p['idx']] = piece_descs
        return descriptors
