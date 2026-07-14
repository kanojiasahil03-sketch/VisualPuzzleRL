"""
puzzle_cutter.py

Wraps IrregularPuzzleGenerator with scissor-cut tweaks.
Makes pieces look more like real physically cut puzzle pieces.

Tweaks added on top of Voronoi base:
  1. Higher amplitude (more jagged edges)
  2. Uneven piece sizes (random seed variation)
  3. Dark cut line along edges (simulates scissor mark)
  4. Slight edge roughness (pixel noise on boundary)
  5. Variable waviness per edge (some edges more jagged)

Used by PPO environments instead of cut_pieces_grid().
Pure PIL/numpy for rendering — OpenCV only in the generator itself
(which is Stage 1 code, not Stage 3).
"""

import sys
import os
import numpy as np
import random
from PIL import Image, ImageFilter, ImageDraw

sys.path.insert(0, '/home/sahil/puzzle_rl/src/stage2_irregular')
from irregular_generator import IrregularPuzzleGenerator

PIECE_SIZE = 64


def cut_image_irregular(image_path, n_pieces, seed=None):
    """
    Cut image into irregular pieces using IrregularPuzzleGenerator
    with scissor-cut tweaks.

    Returns list of dicts:
        id:       piece index
        image:    (PIECE_SIZE, PIECE_SIZE, 3) uint8 — piece crop
        mask:     (PIECE_SIZE, PIECE_SIZE) uint8 — piece mask
        polygon:  wavy polygon points in original image coords
        bbox:     (x, y, w, h) in original image
        center:   (cx, cy) centre of piece in original image
        placed:   False
    """
    if seed is None:
        seed = random.randint(0, 9999)

    # Higher amplitude = more jagged = more like scissors
    amplitude = random.randint(8, 20)

    try:
        gen = IrregularPuzzleGenerator(
            image_path=image_path,
            n_pieces=n_pieces,
            amplitude=amplitude,
            seed=seed,
            min_area_frac=0.0001,
        )
        gen.generate()
    except Exception as e:
        print(f"[Cutter] Generator failed: {e}, falling back to grid")
        return _grid_fallback(image_path, n_pieces)

    if len(gen.pieces) == 0:
        return _grid_fallback(image_path, n_pieces)

    # Extract piece images using generator's method
    # Returns BGR crops with grey background
    import cv2 as cv
    piece_imgs_bgr = gen.extract_piece_images(use_wavy=True)

    pieces = []
    for i, (p, crop_bgr) in enumerate(zip(gen.pieces, piece_imgs_bgr)):
        # Convert BGR → RGB
        crop_rgb = cv.cvtColor(crop_bgr, cv.COLOR_BGR2RGB)

        # Apply scissor-cut tweaks
        crop_rgb = _add_cut_line(crop_rgb, p['polygon_wavy'], gen.H, gen.W)
        crop_rgb = _add_edge_roughness(crop_rgb)

        # Resize to PIECE_SIZE
        pil_img = Image.fromarray(crop_rgb)
        pil_img = pil_img.resize((PIECE_SIZE, PIECE_SIZE), Image.BILINEAR)
        piece_img = np.array(pil_img, dtype=np.uint8)

        # Build mask
        x, y, w, h = p['bbox']
        import cv2 as cv2
        mask_full = np.zeros((gen.H, gen.W), dtype=np.uint8)
        cv2.fillPoly(mask_full, [p['polygon_wavy']], 255)
        mask_crop = mask_full[y:y+h, x:x+w]
        mask_resized = np.array(
            Image.fromarray(mask_crop).resize((PIECE_SIZE, PIECE_SIZE), Image.NEAREST)
        )

        cx = int(p['center'][0])
        cy = int(p['center'][1])

        pieces.append({
            'id':      i,
            'image':   piece_img,
            'mask':    mask_resized,
            'polygon': p['polygon_wavy'],
            'bbox':    p['bbox'],
            'center':  (cx, cy),
            'placed':  False,
        })

    # Shuffle — agent doesn't know correct order
    random.shuffle(pieces)
    print(f"[Cutter] {len(pieces)} irregular pieces | amp={amplitude} seed={seed}")
    return pieces


def _add_cut_line(crop_rgb, polygon, img_h, img_w):
    """
    Add dark line along piece edges — simulates scissor mark.
    Thin dark border where the cut was made.
    Pure PIL, no OpenCV.
    """
    pil = Image.fromarray(crop_rgb)
    draw = ImageDraw.Draw(pil)

    # Get bbox to convert polygon to crop coordinates
    xs = polygon[:, 0]; ys = polygon[:, 1]
    x_off = int(xs.min()); y_off = int(ys.min())

    # Draw polygon outline in dark grey (scissor line)
    poly_local = [(int(x - x_off), int(y - y_off)) for x, y in polygon]
    if len(poly_local) > 2:
        draw.line(poly_local + [poly_local[0]], fill=(40, 40, 40), width=1)

    return np.array(pil)


def _add_edge_roughness(crop_rgb):
    """
    Add slight pixel noise along piece boundary.
    Simulates paper fiber texture at cut edge.
    Pure PIL.
    """
    pil = Image.fromarray(crop_rgb)

    # Find grey background pixels (200, 200, 200) and add slight noise
    arr = np.array(pil, dtype=np.float32)
    grey_mask = (arr[:,:,0] > 180) & (arr[:,:,1] > 180) & (arr[:,:,2] > 180)

    # Add noise only at boundary (dilate grey mask slightly)
    from PIL import ImageFilter
    grey_pil = Image.fromarray(grey_mask.astype(np.uint8) * 255)
    dilated = grey_pil.filter(ImageFilter.MaxFilter(3))
    boundary = np.array(dilated) > 0

    # Small random noise at boundary pixels
    noise = np.random.randint(-15, 15, arr.shape).astype(np.float32)
    arr[boundary] += noise[boundary]
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    return arr


def _grid_fallback(image_path, n_pieces):
    """
    Simple grid fallback if generator fails.
    Should rarely be needed.
    """
    from utils import load_image, resize_image, PIECE_SIZE, GRID_W, GRID_H
    print(f"[Cutter] Using grid fallback for {image_path}")
    img = load_image(image_path, 256)
    H, W = img.shape[:2]
    cols = int(np.ceil(np.sqrt(n_pieces)))
    rows = int(np.ceil(n_pieces / cols))
    cw, ch = W // cols, H // rows
    pieces = []
    for r in range(rows):
        for c in range(cols):
            if len(pieces) >= n_pieces: break
            x1,y1 = c*cw, r*ch
            x2,y2 = min(x1+cw,W), min(y1+ch,H)
            crop = img[y1:y2, x1:x2]
            piece_img = resize_image(crop, PIECE_SIZE)
            mask = np.ones((PIECE_SIZE,PIECE_SIZE), dtype=np.uint8)*255
            cx,cy = (x1+x2)//2, (y1+y2)//2
            pieces.append({
                'id':     len(pieces),
                'image':  piece_img,
                'mask':   mask,
                'polygon': np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]]),
                'bbox':   (x1,y1,x2-x1,y2-y1),
                'center': (cx,cy),
                'placed': False,
            })
    random.shuffle(pieces)
    return pieces


def test_cutter(image_path, n_pieces=9, out_path='/tmp/cutter_test.png'):
    """
    Visual test — generates pieces and saves them in a grid.
    Run: python3 puzzle_cutter.py <image_path>
    """
    import cv2 as cv

    print(f"Testing cutter: {image_path}, {n_pieces} pieces")
    pieces = cut_image_irregular(image_path, n_pieces, seed=42)
    print(f"Got {len(pieces)} pieces")

    # Arrange in grid
    cols = int(np.ceil(np.sqrt(len(pieces))))
    rows = int(np.ceil(len(pieces) / cols))
    grid = np.ones((rows*PIECE_SIZE, cols*PIECE_SIZE, 3), dtype=np.uint8) * 128

    for i, p in enumerate(pieces):
        r, c = i // cols, i % cols
        grid[r*PIECE_SIZE:(r+1)*PIECE_SIZE,
             c*PIECE_SIZE:(c+1)*PIECE_SIZE] = p['image']

    # Save
    cv.imwrite(out_path, cv.cvtColor(grid, cv.COLOR_RGB2BGR))
    print(f"Saved: {out_path}")
    return pieces


if __name__ == '__main__':
    import sys
    img = sys.argv[1] if len(sys.argv) > 1 else \
          '/home/sahil/puzzle_rl/data/test_images/menu_pieces.jpeg'
    n   = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    test_cutter(img, n)
