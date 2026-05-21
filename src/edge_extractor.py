"""
edge_extractor.py
Extracts edge descriptors from each puzzle piece.
Each edge is normalised to a standard coordinate system
so edges from different pieces can be compared.
"""

import numpy as np
import cv2 as cv
import json
import os


def find_piece_corners(mask):
    """
    Find the 4 corners of a piece mask using convex hull extreme points.
    Returns (top_left, top_right, bottom_right, bottom_left).
    """
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL,
                                   cv.CHAIN_APPROX_NONE)
    if not contours:
        return None

    contour = max(contours, key=cv.contourArea)
    pts = contour.reshape(-1, 2)

    # Find bounding box corners
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)

    # Find actual contour points closest to each corner
    corners_target = [
        [x_min, y_min],  # top-left
        [x_max, y_min],  # top-right
        [x_max, y_max],  # bottom-right
        [x_min, y_max],  # bottom-left
    ]

    corners = []
    for target in corners_target:
        dists = np.linalg.norm(pts - target, axis=1)
        closest_idx = np.argmin(dists)
        corners.append((closest_idx, pts[closest_idx]))

    # Sort by contour index
    corners.sort(key=lambda x: x[0])

    return [c[1] for c in corners], [c[0] for c in corners]


def split_contour_into_edges(contour, corners_data):
    """
    Split the piece contour into 4 edges at the corner points.
    Returns [top_edge, right_edge, bottom_edge, left_edge].
    Each edge is a numpy array of (x, y) points including the wavy cut.
    """
    pts = contour.reshape(-1, 2)
    n   = len(pts)

    corner_pts, corner_indices = corners_data

    # Sort corners by index in contour
    sorted_corners = sorted(zip(corner_indices, corner_pts),
                            key=lambda x: x[0])
    idx0, pt0 = sorted_corners[0]
    idx1, pt1 = sorted_corners[1]
    idx2, pt2 = sorted_corners[2]
    idx3, pt3 = sorted_corners[3]

    def get_segment(start, end):
        if start <= end:
            return pts[start:end+1]
        else:
            return np.vstack([pts[start:], pts[:end+1]])

    # Segments between consecutive corners
    seg0 = get_segment(idx0, idx1)
    seg1 = get_segment(idx1, idx2)
    seg2 = get_segment(idx2, idx3)
    seg3 = get_segment(idx3, idx0)

    # Identify which segment is which edge based on direction
    def avg_y(seg): return np.mean(seg[:, 1])
    def avg_x(seg): return np.mean(seg[:, 0])

    segments = [(seg0, avg_y(seg0), avg_x(seg0)),
                (seg1, avg_y(seg1), avg_x(seg1)),
                (seg2, avg_y(seg2), avg_x(seg2)),
                (seg3, avg_y(seg3), avg_x(seg3))]

    # Top edge = lowest avg_y, bottom = highest avg_y
    # Left edge = lowest avg_x, right = highest avg_x
    sorted_by_y = sorted(segments, key=lambda s: s[1])
    sorted_by_x = sorted(segments, key=lambda s: s[2])

    top_edge    = sorted_by_y[0][0]
    bottom_edge = sorted_by_y[-1][0]
    left_edge   = sorted_by_x[0][0]
    right_edge  = sorted_by_x[-1][0]

    return [top_edge, right_edge, bottom_edge, left_edge]



def normalise_edge(edge_points, n_samples=50):
    """
    Normalise an edge to standard coordinate system.
    - Translate so start = (0, 0)
    - Rotate so end = (1, 0)
    - Scale to unit length
    Returns array of n_samples (x, y) points.
    """
    if len(edge_points) < 2:
        return np.zeros((n_samples, 2))

    start = edge_points[0].astype(np.float64)
    end   = edge_points[-1].astype(np.float64)

    # Translate
    translated = edge_points.astype(np.float64) - start

    # Rotate to align start→end with x-axis
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = np.sqrt(dx**2 + dy**2)

    if length < 1e-6:
        return np.zeros((n_samples, 2))

    angle = np.arctan2(dy, dx)
    cos_a, sin_a = np.cos(-angle), np.sin(-angle)
    rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    rotated = (rot_matrix @ translated.T).T

    # Scale to unit length
    normalised = rotated / length

    # Resample to fixed number of points
    resampled = resample_edge(normalised, n_samples)

    return resampled


def resample_edge(edge_points, n_samples=50):
    """Resample edge to exactly n_samples evenly-spaced points."""
    if len(edge_points) < 2:
        return np.zeros((n_samples, 2))

    # Compute cumulative arc length
    diffs = np.diff(edge_points, axis=0)
    dists = np.sqrt((diffs**2).sum(axis=1))
    cumulative = np.concatenate([[0], np.cumsum(dists)])
    total = cumulative[-1]

    if total < 1e-6:
        return np.zeros((n_samples, 2))

    # Sample at uniform intervals
    sample_dists = np.linspace(0, total, n_samples)
    resampled_x = np.interp(sample_dists, cumulative, edge_points[:, 0])
    resampled_y = np.interp(sample_dists, cumulative, edge_points[:, 1])

    return np.column_stack([resampled_x, resampled_y])


def extract_pixel_strip(image, mask, edge_points, strip_width=8):
    """
    Extract a strip of pixels along an edge from the piece interior.
    Used for colour compatibility scoring.
    """
    H, W = image.shape[:2]
    strips = []

    for pt in edge_points[::5]:  # sample every 5th point
        x, y = int(pt[0]), int(pt[1])

        # Sample pixels in a small window around this point
        x1 = max(0, x - strip_width//2)
        x2 = min(W, x + strip_width//2)
        y1 = max(0, y - strip_width//2)
        y2 = min(H, y + strip_width//2)

        if x2 > x1 and y2 > y1:
            patch = image[y1:y2, x1:x2]
            if patch.size > 0:
                strips.append(patch.reshape(-1, 3))

    if strips:
        return np.vstack(strips)
    return np.zeros((1, 3), dtype=np.uint8)


class EdgeExtractor:
    """
    Extracts and stores edge descriptors for all puzzle pieces.
    
    Usage:
        extractor = EdgeExtractor(pieces, original_image)
        extractor.extract_all()
        descriptors = extractor.descriptors
    """

    def __init__(self, pieces, original_image, n_samples=50):
        self.pieces         = pieces
        self.original_image = original_image
        self.n_samples      = n_samples
        self.descriptors    = []  # one per piece
        # Edge indices: 0=top, 1=right, 2=bottom, 3=left
        self.EDGE_NAMES = ['top', 'right', 'bottom', 'left']

    def extract_all(self):
        """Extract edge descriptors for all pieces."""
        self.descriptors = []

        for piece in self.pieces:
            desc = self._extract_piece_edges(piece)
            self.descriptors.append(desc)
            print(f"Piece {piece['idx']}: extracted {len(desc['edges'])} edges")

        return self.descriptors

    def _extract_piece_edges(self, piece):
        """Extract edge descriptors for one piece."""
        mask = piece['mask']
        img  = piece['image']

        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL,
                                    cv.CHAIN_APPROX_NONE)
        if not contours:
            return {'idx': piece['idx'], 'edges': []}

        contour = max(contours, key=cv.contourArea)

        corners_data = find_piece_corners(mask)
        if corners_data is None:
            return {'idx': piece['idx'], 'edges': []}

        try:
            raw_edges = split_contour_into_edges(contour, corners_data)
        except Exception as e:
            print(f"  Warning piece {piece['idx']}: {e}")
            return {'idx': piece['idx'], 'edges': []}

        edges = []
        for edge_idx, (raw_edge, name) in enumerate(
                zip(raw_edges, self.EDGE_NAMES)):

            normalised = normalise_edge(raw_edge, self.n_samples)

            bx, by, bw, bh = piece['bbox']
            raw_edge_orig = raw_edge.copy().astype(np.float32)
            raw_edge_orig[:, 0] += bx
            raw_edge_orig[:, 1] += by

            H_orig, W_orig = self.original_image.shape[:2]
            colour_strip = extract_pixel_strip(
                self.original_image,
                np.ones((H_orig, W_orig), dtype=np.uint8) * 255,
                raw_edge_orig
            )

            edges.append({
                'edge_idx':     edge_idx,
                'name':         name,
                'raw':          raw_edge.tolist(),
                'normalised':   normalised.tolist(),
                'colour_strip': colour_strip.tolist(),
                'is_border':    self._is_border_edge(piece, edge_idx),
            })

        return {
            'idx':     piece['idx'],
            'row':     piece['row'],
            'col':     piece['col'],
            'edges':   edges,
            'corners': [c.tolist() for c in corners_data[0]],
        }



    def _is_border_edge(self, piece, edge_idx):
        """Check if this edge is on the puzzle border."""
        row, col = piece['row'], piece['col']
        n_rows = max(p['row'] for p in self.pieces) + 1
        n_cols = max(p['col'] for p in self.pieces) + 1

        if edge_idx == 0 and row == 0:         return True  # top border
        if edge_idx == 1 and col == n_cols-1:  return True  # right border
        if edge_idx == 2 and row == n_rows-1:  return True  # bottom border
        if edge_idx == 3 and col == 0:         return True  # left border
        return False


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from puzzle_generator import PuzzleGenerator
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

    print(f'\nExtracted descriptors for {len(descriptors)} pieces')
    print(f'Each piece has {len(descriptors[0]["edges"])} edges')
    print(f'Each edge has {len(descriptors[0]["edges"][0]["normalised"])} sample points')
    print('\nBorder edges:')
    for desc in descriptors:
        borders = [e["name"] for e in desc["edges"] if e["is_border"]]
        print(f'  Piece {desc["idx"]} (row={desc["row"]},col={desc["col"]}): {borders}')