"""
irregular_generator.py
Generates irregular (Voronoi-based) puzzle pieces with wavy edges.
No grid structure - pieces are irregular polygons of varying size/shape.
"""
import numpy as np
import cv2 as cv
from scipy.spatial import Voronoi
from scipy.ndimage import gaussian_filter1d


def make_wavy_segment(p1, p2, n_points=15, amplitude=15, seed=None):
    """Wavy line between p1 and p2, endpoints fixed."""
    if seed is not None:
        np.random.seed(seed)
    p1, p2 = np.array(p1, dtype=float), np.array(p2, dtype=float)
    dx, dy = p2 - p1
    length = np.hypot(dx, dy)
    if length < 1e-6:
        return np.array([p1, p2])
    perp = np.array([-dy, dx]) / length

    t = np.linspace(0, 1, n_points)
    offsets = np.random.randn(n_points) * amplitude
    offsets[0] = 0
    offsets[-1] = 0
    offsets = gaussian_filter1d(offsets, sigma=2)

    pts = p1[None, :] + t[:, None] * (p2 - p1)[None, :] + offsets[:, None] * perp[None, :]
    return pts


class IrregularPuzzleGenerator:
    def __init__(self, image_path, n_pieces=12, amplitude=12, seed=42,
                 min_area_frac=0.002):
        self.image_path = image_path
        self.n_pieces   = n_pieces
        self.amplitude  = amplitude
        self.seed       = seed
        self.min_area_frac = min_area_frac

        self.image = cv.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image: {image_path}")
        self.H, self.W = self.image.shape[:2]
        print(f"Image loaded: {self.W}x{self.H}")
        print(f"Target pieces: {n_pieces}")

        self.points = None
        self.vor    = None
        self.pieces = []  # list of dicts

    def _generate_points(self):
        np.random.seed(self.seed)
        W, H = self.W, self.H
        corner_points = np.array([
            [W*0.04, H*0.04], [W*0.96, H*0.04],
            [W*0.04, H*0.96], [W*0.96, H*0.96],
        ])
        n_random = max(self.n_pieces - 4, 0)
        random_points = np.random.rand(n_random, 2) * [W, H]
        points = np.vstack([corner_points, random_points])

        boundary_points = np.array([
            [-W, -H], [2*W, -H], [-W, 2*H], [2*W, 2*H],
            [W/2, -H], [W/2, 2*H], [-W, H/2], [2*W, H/2]
        ])
        self.points = points
        self.all_points = np.vstack([points, boundary_points])

    def _polygon_for_point(self, point_idx):
        region_idx = self.vor.point_region[point_idx]
        region = self.vor.regions[region_idx]
        if len(region) < 3:
            return None
        # Replace infinite vertices (-1) with clipped boundary points
        verts = []
        for v in region:
            if v == -1:
                # Use the seed point itself as fallback
                verts.append(self.points[point_idx])
            else:
                verts.append(self.vor.vertices[v])
        poly = np.array(verts)
        poly = np.clip(poly, [0, 0], [self.W-1, self.H-1])

        # Remove consecutive duplicate vertices (zero-length edges from clipping)
        keep = [poly[0]]
        for p in poly[1:]:
            if np.linalg.norm(p - keep[-1]) > 1.0:
                keep.append(p)
        # also check wrap-around (last vs first)
        if len(keep) > 1 and np.linalg.norm(keep[-1] - keep[0]) < 1.0:
            keep = keep[:-1]
        if len(keep) < 3:
            return None
        return np.array(keep)

    def generate(self):
        self._generate_points()
        self.vor = Voronoi(self.all_points)

        min_area = self.min_area_frac * self.W * self.H

        for i in range(self.n_pieces):
            poly = self._polygon_for_point(i)
            if poly is None:
                continue
            poly_int = poly.astype(np.int32)
            area = cv.contourArea(poly_int)
            if area < min_area:
                print(f"  Piece {i}: area {area:.0f} < min {min_area:.0f}, skipping")
                continue

            # Apply waviness to each edge of the polygon
            wavy_poly_pts = []
            edge_segments = []
            n = len(poly)
            for e in range(n):
                p1 = poly[e]
                p2 = poly[(e+1) % n]
                seg_seed = self.seed + i*1000 + e
                seg = make_wavy_segment(p1, p2, n_points=15,
                                        amplitude=self.amplitude, seed=seg_seed)
                # avoid duplicating shared endpoint
                wavy_poly_pts.append(seg[:-1])
                edge_segments.append({
                    'edge_idx': e,
                    'p1_straight': p1,
                    'p2_straight': p2,
                    'points': seg,
                })
            wavy_poly = np.vstack(wavy_poly_pts)
            wavy_poly = np.clip(wavy_poly, [0,0], [self.W-1, self.H-1]).astype(np.int32)

            self.pieces.append({
                'idx': i,
                'center': self.points[i],
                'polygon_straight': poly_int,
                'polygon_wavy': wavy_poly,
                'n_edges': n,
                'edges': edge_segments,
            })

        # Merge tiny pieces into nearest neighbour
        areas = [cv.contourArea(p['polygon_straight']) for p in self.pieces]
        avg_area = sum(areas) / max(len(areas), 1)
        min_valid = avg_area * 0.15

        keep, tiny = [], []
        for p, a in zip(self.pieces, areas):
            (tiny if a < min_valid else keep).append(p)

        if tiny:
            print(f"  Merging {len(tiny)} tiny pieces")
            keep_centers = np.array([p['center'] for p in keep])
            for tp in tiny:
                tc = np.array(tp['center'])
                nearest = int(np.argmin(np.linalg.norm(keep_centers - tc, axis=1)))
                combined = np.vstack([
                    keep[nearest]['polygon_straight'].reshape(-1,2),
                    tp['polygon_straight'].reshape(-1,2)
                ])
                hull = cv.convexHull(combined).reshape(-1,2)
                keep[nearest]['polygon_straight'] = hull
                keep[nearest]['polygon_wavy'] = hull
            self.pieces = keep

        print(f"Generated {len(self.pieces)} valid pieces (target {self.n_pieces})")
        return self.pieces

    def get_adjacency(self):
        """
        Return adjacency as set of (i, j) pairs for pieces i,j whose
        Voronoi cells share a ridge (i.e. are neighbours).
        """
        adjacency = set()
        valid_idx = {p['idx'] for p in self.pieces}
        for (a, b) in self.vor.ridge_points:
            if a in valid_idx and b in valid_idx:
                if a < self.n_pieces and b < self.n_pieces:  # exclude boundary points
                    adjacency.add((min(a,b), max(a,b)))
        return adjacency


    def get_edge_adjacency(self, dist_thresh=5.0):
        """
        For each pair of adjacent pieces (sharing a Voronoi ridge),
        find which edge of piece A corresponds to which edge of piece B.
        Two edges correspond if their straight-line midpoints are close.
        Returns dict: (piece_a, edge_a) -> (piece_b, edge_b)
        """
        edge_adjacency = {}
        piece_adjacency = self.get_adjacency()

        # Precompute edge midpoints for all pieces
        midpoints = {}  # (piece_idx, edge_idx) -> (x, y)
        for p in self.pieces:
            for edge in p['edges']:
                mid = (edge['p1_straight'] + edge['p2_straight']) / 2.0
                midpoints[(p['idx'], edge['edge_idx'])] = mid

        for (a, b) in piece_adjacency:
            pa = next(p for p in self.pieces if p['idx'] == a)
            pb = next(p for p in self.pieces if p['idx'] == b)
            best_pair = None
            best_dist = float('inf')
            for ea in pa['edges']:
                for eb in pb['edges']:
                    ma = midpoints[(a, ea['edge_idx'])]
                    mb = midpoints[(b, eb['edge_idx'])]
                    d = np.linalg.norm(ma - mb)
                    if d < best_dist:
                        best_dist = d
                        best_pair = (ea['edge_idx'], eb['edge_idx'])
            if best_pair is not None and best_dist < dist_thresh:
                ea_idx, eb_idx = best_pair
                edge_adjacency[(a, ea_idx)] = (b, eb_idx)
                edge_adjacency[(b, eb_idx)] = (a, ea_idx)

        return edge_adjacency

    def extract_piece_images(self, use_wavy=True):
        """Extract each piece as a cropped image with grey background."""
        images = []
        for p in self.pieces:
            poly = p['polygon_wavy'] if use_wavy else p['polygon_straight']
            mask = np.zeros((self.H, self.W), dtype=np.uint8)
            cv.fillPoly(mask, [poly], 255)

            piece_img = self.image.copy()
            piece_img[mask == 0] = [200, 200, 200]

            x, y, w, h = cv.boundingRect(poly)
            crop = piece_img[y:y+h, x:x+w]
            images.append(crop)
            p['bbox'] = (x, y, w, h)
        return images
