"""
reference_matcher.py
Localized template matching against the reference (uncut) image.
For a candidate piece and an expected position (derived from an
already-placed neighbour), score how well the piece's content
matches the reference image at that position.
"""
import numpy as np
import cv2 as cv


def expected_region(neighbour_edge_p1, neighbour_edge_p2, neighbour_center,
                     candidate_size, image_shape):
    """
    Estimate where a candidate piece should sit, using the actual
    geometric edge that connects to it.

    neighbour_edge_p1, neighbour_edge_p2: straight-line endpoints of the
        connecting edge, in reference-image coordinates
    neighbour_center: (x, y) center of the neighbour piece (e.g. polygon centroid)
    candidate_size: (w, h) bounding box size of the candidate piece
    image_shape: (H, W) of reference image

    The candidate should sit on the OPPOSITE side of the edge from
    the neighbour's center (i.e. continue past the edge).

    Returns (x, y, w, h) expected bbox for the candidate, clipped to image.
    """
    H, W = image_shape
    cw, ch = candidate_size

    p1 = np.array(neighbour_edge_p1, dtype=float)
    p2 = np.array(neighbour_edge_p2, dtype=float)
    edge_mid = (p1 + p2) / 2.0

    center = np.array(neighbour_center, dtype=float)

    # direction from neighbour center to edge midpoint, continued outward
    direction = edge_mid - center
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        direction = np.array([1.0, 0.0])
    else:
        direction = direction / norm

    # candidate center = edge midpoint + half its own size in that direction
    cand_center = edge_mid + direction * (max(cw, ch) / 2.0)

    x = int(np.clip(cand_center[0] - cw/2, 0, max(W - cw, 0)))
    y = int(np.clip(cand_center[1] - ch/2, 0, max(H - ch, 0)))
    w = int(min(cw, W - x))
    h = int(min(ch, H - y))
    return (x, y, w, h)


def reference_match_score(piece_img, reference, expected_bbox):
    """
    Compare piece_img against the reference image region at expected_bbox.
    Returns score in [0,1], higher = better match.
    """
    ex, ey, ew, eh = expected_bbox
    if ew <= 0 or eh <= 0:
        return 0.0
    ref_region = reference[ey:ey+eh, ex:ex+ew]

    piece_resized = cv.resize(piece_img, (ew, eh))

    grey_mask = np.all(np.abs(piece_resized.astype(int) - 200) < 10, axis=2)
    valid = ~grey_mask
    if valid.sum() < 10:
        return 0.0

    diff = np.abs(piece_resized.astype(float) - ref_region.astype(float))
    mean_diff = diff[valid].mean()
    return float(1.0 / (1.0 + mean_diff / 30.0))
