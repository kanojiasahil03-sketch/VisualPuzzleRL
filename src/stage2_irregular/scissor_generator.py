"""
scissor_generator.py
Recursive polygon splitting to simulate scissor cuts.
- Starts with full image rectangle
- Each cut is a random diagonal line (any angle) across a polygon
- Produces triangles, pentagons, irregular polygons — no grid, no gaps
- Wavy edges: each straight cut gets slight natural waviness added
- No ultra-thin pieces: aspect ratio + area checks before committing a cut
"""
import numpy as np
import cv2 as cv
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon, LineString, MultiPolygon
from shapely.ops import split, unary_union
import warnings
warnings.filterwarnings('ignore')


def make_wavy_line_pts(p1, p2, n_points=20, amplitude=8, seed=None):
    """Straight cut with slight waviness — like scissors naturally wandering."""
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
    offsets = gaussian_filter1d(offsets, sigma=3)

    pts = p1 + t[:,None] * (p2-p1) + offsets[:,None] * perp
    return pts


def split_polygon(poly, seed=None, n_attempts=10):
    """
    Split a shapely Polygon with a random diagonal cut.
    Returns two Polygons, or None if no valid split found.
    """
    if seed is not None:
        np.random.seed(seed)

    bounds = poly.bounds  # minx, miny, maxx, maxy
    minx, miny, maxx, maxy = bounds
    W = maxx - minx
    H = maxy - miny
    cx, cy = (minx+maxx)/2, (miny+maxy)/2

    for attempt in range(n_attempts):
        # Random angle for the cut
        angle = np.random.uniform(0, np.pi)
        # Random offset from center (-30% to +30% of size)
        offset_x = np.random.uniform(-0.3, 0.3) * W
        offset_y = np.random.uniform(-0.3, 0.3) * H

        # Cut line: extend far beyond polygon bounds
        ext = max(W, H) * 2
        dx, dy = np.cos(angle), np.sin(angle)
        px, py = cx + offset_x, cy + offset_y

        p1 = (px - dx*ext, py - dy*ext)
        p2 = (px + dx*ext, py + dy*ext)
        line = LineString([p1, p2])

        try:
            result = split(poly, line)
        except Exception:
            continue

        geoms = list(result.geoms)
        if len(geoms) != 2:
            continue

        a, b = geoms[0], geoms[1]

        # Reject ultra-thin pieces
        # Check: area must be at least 15% of original
        orig_area = poly.area
        if a.area < 0.12 * orig_area or b.area < 0.12 * orig_area:
            continue

        # Check: neither piece should be too elongated
        # Use bounding box aspect ratio
        def aspect(p):
            bx1,by1,bx2,by2 = p.bounds
            w,h = bx2-bx1, by2-by1
            if min(w,h) < 1e-6:
                return 999
            return max(w,h) / min(w,h)

        if aspect(a) > 5 or aspect(b) > 5:
            continue

        return a, b

    return None


class ScissorPuzzleGenerator:
    def __init__(self, image_path, n_pieces=50, amplitude=10, seed=42,
                 min_area_frac=0.005):
        self.image_path    = image_path
        self.n_pieces      = n_pieces
        self.amplitude     = amplitude
        self.seed          = seed
        self.min_area_frac = min_area_frac

        self.image = cv.imread(image_path)
        if self.image is None:
            raise ValueError(f"Cannot load: {image_path}")
        self.H, self.W = self.image.shape[:2]
        print(f"Image: {self.W}x{self.H}, target {n_pieces} pieces")

        self.pieces = []

    def generate(self):
        np.random.seed(self.seed)

        # Start with full image as one polygon
        full = Polygon([
            (0, 0), (self.W, 0),
            (self.W, self.H), (0, self.H)
        ])

        polygons = [full]
        split_seed = self.seed

        # Keep splitting the largest polygon until we reach n_pieces
        while len(polygons) < self.n_pieces:
            # Sort by area descending, split the largest
            polygons.sort(key=lambda p: p.area, reverse=True)
            target = polygons[0]

            result = split_polygon(target, seed=split_seed)
            split_seed += 1

            if result is None:
                # Can't split this one further cleanly — try next largest
                if len(polygons) > 1:
                    polygons.append(polygons.pop(0))
                else:
                    break
                continue

            polygons.pop(0)
            polygons.extend(result)

        # Convert shapely polygons to piece dicts
        self.pieces = []
        min_area = self.min_area_frac * self.W * self.H

        for i, poly in enumerate(polygons):
            if poly.area < min_area:
                continue
            coords = np.array(poly.exterior.coords[:-1], dtype=np.float32)
            n_verts = len(coords)

            # Build wavy polygon edges
            wavy_pts = []
            for e in range(n_verts):
                p1 = coords[e]
                p2 = coords[(e+1) % n_verts]
                seg_seed = self.seed + i*1000 + e
                seg = make_wavy_line_pts(p1, p2, n_points=20,
                                          amplitude=self.amplitude,
                                          seed=seg_seed)
                wavy_pts.append(seg[:-1])

            wavy_poly = np.vstack(wavy_pts)
            wavy_poly = np.clip(wavy_poly, [0,0], [self.W-1, self.H-1])
            wavy_poly = wavy_poly.astype(np.int32)

            straight_poly = np.clip(coords, [0,0], [self.W-1, self.H-1]).astype(np.int32)

            self.pieces.append({
                'idx': i,
                'polygon_straight': straight_poly,
                'polygon_wavy': wavy_poly,
                'n_edges': n_verts,
                'area': poly.area,
                'center': np.array(poly.centroid.coords[0]),
                'edges': [
                    {
                        'edge_idx': e,
                        'p1_straight': coords[e],
                        'p2_straight': coords[(e+1) % n_verts],
                        'points': make_wavy_line_pts(
                            coords[e], coords[(e+1) % n_verts],
                            n_points=20, amplitude=self.amplitude,
                            seed=self.seed + i*1000 + e
                        )
                    }
                    for e in range(n_verts)
                ]
            })

        print(f"Generated {len(self.pieces)} pieces")
        edge_counts = [p['n_edges'] for p in self.pieces]
        print(f"Edge counts: min={min(edge_counts)}, max={max(edge_counts)}, avg={np.mean(edge_counts):.1f}")
        return self.pieces

    def get_adjacency(self, dist_thresh=8.0):
        """Piece-level adjacency: pieces sharing an edge midpoint."""
        adjacency = set()
        for i, pi in enumerate(self.pieces):
            for j, pj in enumerate(self.pieces):
                if j <= i:
                    continue
                # Check if any edge of pi is close to any edge of pj
                for ei in pi['edges']:
                    mi = (ei['p1_straight'] + ei['p2_straight']) / 2
                    for ej in pj['edges']:
                        mj = (ej['p1_straight'] + ej['p2_straight']) / 2
                        if np.linalg.norm(mi - mj) < dist_thresh:
                            adjacency.add((i, j))
        return adjacency

    def get_edge_adjacency(self, dist_thresh=8.0):
        """Edge-level adjacency: (piece_i, edge_i) <-> (piece_j, edge_j)."""
        edge_adj = {}
        for i, pi in enumerate(self.pieces):
            for j, pj in enumerate(self.pieces):
                if j <= i:
                    continue
                best_dist = float('inf')
                best_pair = None
                for ei in pi['edges']:
                    mi = (ei['p1_straight'] + ei['p2_straight']) / 2
                    for ej in pj['edges']:
                        mj = (ej['p1_straight'] + ej['p2_straight']) / 2
                        d = np.linalg.norm(mi - mj)
                        if d < best_dist:
                            best_dist = d
                            best_pair = (ei['edge_idx'], ej['edge_idx'])
                if best_pair and best_dist < dist_thresh:
                    ea, eb = best_pair
                    edge_adj[(i, ea)] = (j, eb)
                    edge_adj[(j, eb)] = (i, ea)
        return edge_adj

    def extract_piece_images(self, use_wavy=True):
        images = []
        for p in self.pieces:
            poly = p['polygon_wavy'] if use_wavy else p['polygon_straight']
            mask = np.zeros((self.H, self.W), dtype=np.uint8)
            cv.fillPoly(mask, [poly], 255)
            piece_img = self.image.copy()
            piece_img[mask == 0] = [200, 200, 200]
            x, y, w, h = cv.boundingRect(poly)
            x, y = max(x,0), max(y,0)
            w = min(w, self.W-x)
            h = min(h, self.H-y)
            crop = piece_img[y:y+h, x:x+w]
            p['bbox'] = (x, y, w, h)
            images.append(crop)
        return images

    def visualise_cuts(self, output_path):
        """Show all cut lines on the original image."""
        vis = self.image.copy()
        colors = [(255,80,80),(80,255,80),(80,80,255),(255,255,80),
                  (255,80,255),(80,255,255),(255,160,80),(160,255,80)]
        for i, p in enumerate(self.pieces):
            color = colors[i % len(colors)]
            cv.polylines(vis, [p['polygon_wavy']], True, (255,255,255), 2)
            cx, cy = p['center'].astype(int)
            cx = np.clip(cx, 0, self.W-1)
            cy = np.clip(cy, 0, self.H-1)
            cv.putText(vis, str(p['idx']), (cx, cy),
                       cv.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,0), 1)
        cv.imwrite(output_path, vis)
        print(f"Saved: {output_path}")
