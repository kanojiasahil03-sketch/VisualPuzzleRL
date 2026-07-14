"""
simple_cutter.py

Lightweight irregular piece generator.
No Voronoi. No scipy. Pure numpy + PIL.

Cuts image into N irregular pieces using random polygon cuts.
Fast enough to run during training without pre-generation.

Method:
  1. Divide image into rough grid cells
  2. Add random offsets to grid corners (makes irregular shapes)
  3. Each piece = polygon defined by its perturbed corners
  4. Extract piece pixels using polygon mask
"""

import numpy as np
from PIL import Image, ImageDraw
import random

PIECE_SIZE = 64


def cut_image_simple(image_path, n_pieces, seed=None):
    """
    Cut image into N irregular pieces.
    Fast, lightweight, no external dependencies beyond PIL/numpy.

    Returns list of dicts:
        id:      piece index
        image:   (PIECE_SIZE, PIECE_SIZE, 3) uint8
        mask:    (PIECE_SIZE, PIECE_SIZE) uint8
        center:  (cx, cy) in original image coords
        placed:  False
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    arr  = np.array(img, dtype=np.uint8)

    # Determine grid layout
    cols = int(np.ceil(np.sqrt(n_pieces)))
    rows = int(np.ceil(n_pieces / cols))

    # Base grid points (cols+1 x rows+1 grid of corners)
    # Add random jitter to make irregular shapes
    jitter_x = W / cols * 0.35   # max 35% jitter
    jitter_y = H / rows * 0.35

    # Generate perturbed grid points
    grid = {}
    for r in range(rows + 1):
        for c in range(cols + 1):
            base_x = c * W / cols
            base_y = r * H / rows
            # No jitter on boundary points (keeps pieces inside image)
            if 0 < c < cols and 0 < r < rows:
                jx = np.random.uniform(-jitter_x, jitter_x)
                jy = np.random.uniform(-jitter_y, jitter_y)
            else:
                jx, jy = 0, 0
            grid[(r, c)] = (
                int(np.clip(base_x + jx, 0, W-1)),
                int(np.clip(base_y + jy, 0, H-1)),
            )

    # Each cell becomes one piece
    pieces = []
    piece_id = 0
    for r in range(rows):
        for c in range(cols):
            if piece_id >= n_pieces:
                break

            # Four corners of this cell (perturbed)
            tl = grid[(r,   c  )]
            tr = grid[(r,   c+1)]
            br = grid[(r+1, c+1)]
            bl = grid[(r+1, c  )]

            # Add extra midpoint jitter for more irregular edges
            # Top edge midpoint
            tm = _midpoint_jitter(tl, tr, jitter_x, jitter_y)
            # Right edge midpoint
            rm = _midpoint_jitter(tr, br, jitter_x, jitter_y)
            # Bottom edge midpoint
            bm = _midpoint_jitter(br, bl, jitter_x, jitter_y)
            # Left edge midpoint
            lm = _midpoint_jitter(bl, tl, jitter_x, jitter_y)

            # Polygon: 8-point irregular shape
            polygon = [tl, tm, tr, rm, br, bm, bl, lm]
            polygon = [(int(np.clip(x,0,W-1)), int(np.clip(y,0,H-1)))
                       for x,y in polygon]

            # Get bounding box
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            x1, x2 = max(0,min(xs)), min(W,max(xs)+1)
            y1, y2 = max(0,min(ys)), min(H,max(ys)+1)

            if x2 <= x1 or y2 <= y1:
                piece_id += 1
                continue

            # Create mask for this polygon
            mask_full = Image.new("L", (W, H), 0)
            ImageDraw.Draw(mask_full).polygon(polygon, fill=255)
            mask_arr = np.array(mask_full)

            # Extract piece — grey background where mask=0
            piece_full = arr.copy()
            piece_full[mask_arr == 0] = 200  # grey background

            # Crop to bounding box
            crop     = piece_full[y1:y2, x1:x2]
            mask_crop = mask_arr[y1:y2, x1:x2]

            # Resize to PIECE_SIZE
            pil_crop = Image.fromarray(crop).resize(
                (PIECE_SIZE, PIECE_SIZE), Image.BILINEAR)
            pil_mask = Image.fromarray(mask_crop).resize(
                (PIECE_SIZE, PIECE_SIZE), Image.NEAREST)

            piece_img  = np.array(pil_crop, dtype=np.uint8)
            piece_mask = np.array(pil_mask, dtype=np.uint8)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            grid_gx = c * 8 // cols
            grid_gy = r * 8 // rows
            pieces.append({
                "id":       piece_id,
                "image":    piece_img,
                "mask":     piece_mask,
                "center":   (cx, cy),
                "bbox":     (x1, y1, x2-x1, y2-y1),
                "gx":       grid_gx,
                "gy":       grid_gy,
                "true_rot": 0,
                "placed":   False,
            })
            piece_id += 1

    random.shuffle(pieces)
    # Re-assign IDs after shuffle
    for i, p in enumerate(pieces):
        p["id"] = i

    return pieces


def _midpoint_jitter(p1, p2, jx, jy):
    """Midpoint between two points with random jitter."""
    mx = (p1[0] + p2[0]) / 2 + np.random.uniform(-jx*0.5, jx*0.5)
    my = (p1[1] + p2[1]) / 2 + np.random.uniform(-jy*0.5, jy*0.5)
    return (mx, my)


def test_cutter(image_path, n_pieces=9, out_path="/tmp/simple_cut_test.png"):
    """Visual test — saves grid of cut pieces."""
    import time
    t0     = time.time()
    pieces = cut_image_simple(image_path, n_pieces, seed=42)
    dt     = time.time() - t0
    print(f"Cut {len(pieces)} pieces in {dt:.3f}s")

    cols = int(np.ceil(np.sqrt(len(pieces))))
    rows = int(np.ceil(len(pieces) / cols))
    grid = np.ones((rows*PIECE_SIZE, cols*PIECE_SIZE, 3), dtype=np.uint8) * 128

    for i, p in enumerate(pieces):
        r = i // cols
        c = i % cols
        grid[r*PIECE_SIZE:(r+1)*PIECE_SIZE,
             c*PIECE_SIZE:(c+1)*PIECE_SIZE] = p["image"]

    Image.fromarray(grid).save(out_path)
    print(f"Saved: {out_path}")
    return pieces


if __name__ == "__main__":
    import sys
    img = sys.argv[1] if len(sys.argv) > 1 else           "/home/sahil/puzzle_rl/data/test_images/menu_reference.jpeg"
    n   = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    test_cutter(img, n)
