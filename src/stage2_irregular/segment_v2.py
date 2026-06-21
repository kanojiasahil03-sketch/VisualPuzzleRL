"""
segment_v2.py - Better segmentation for white paper on light background.
Uses shadow/edge detection to find paper piece boundaries.
"""
import numpy as np
import cv2 as cv
import os


def segment_pieces_v2(image_path, output_dir, debug=True):
    os.makedirs(output_dir, exist_ok=True)

    img = cv.imread(image_path)
    H, W = img.shape[:2]
    scale = min(1200/W, 1600/H, 1.0)
    if scale < 1.0:
        img = cv.resize(img, (int(W*scale), int(H*scale)))
        H, W = img.shape[:2]
    print(f"Image: {W}x{H}")

    grey = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Paper pieces cast slight shadows on background
    # Use Canny edge detection to find paper edges
    blurred = cv.GaussianBlur(grey, (3,3), 0)
    edges = cv.Canny(blurred, 20, 60)

    # Dilate edges to close gaps
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (4,4))
    dilated = cv.dilate(edges, kernel, iterations=3)
    closed  = cv.morphologyEx(dilated, cv.MORPH_CLOSE, kernel, iterations=4)

    # Find contours
    contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL,
                                   cv.CHAIN_APPROX_SIMPLE)

    total_area = H * W
    min_area = 0.008 * total_area
    max_area = 0.45  * total_area

    pieces = []
    for cnt in contours:
        area = cv.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv.boundingRect(cnt)
        aspect = max(w,h) / max(min(w,h), 1)
        if aspect > 7:
            continue

        # Convex hull to get cleaner piece shape
        hull = cv.convexHull(cnt)
        hull_area = cv.contourArea(hull)
        if hull_area < min_area:
            continue

        mask = np.zeros((H, W), dtype=np.uint8)
        cv.fillPoly(mask, [hull], 255)

        piece_img = img.copy()
        piece_img[mask == 0] = [200, 200, 200]
        x, y, w, h = cv.boundingRect(hull)
        crop = piece_img[y:y+h, x:x+w]

        pieces.append({
            'idx': len(pieces),
            'image': crop,
            'contour': hull,
            'bbox': (x, y, w, h),
            'area': hull_area,
        })
        cv.imwrite(f'{output_dir}/piece_{len(pieces)-1:02d}.png', crop)

    print(f"Extracted {len(pieces)} pieces")

    if debug:
        vis = img.copy()
        for p in pieces:
            cv.drawContours(vis, [p['contour']], -1, (0,255,0), 2)
            x,y,w,h = p['bbox']
            cv.putText(vis, str(p['idx']), (x+5,y+25),
                      cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        cv.imwrite(f'{output_dir}/debug_v2.png', vis)

        # Also save edge map for inspection
        cv.imwrite(f'{output_dir}/edges.png', closed)

    return pieces, img


if __name__ == '__main__':
    img_path = '/home/sahil/puzzle_rl/data/test_images/IMG_5541.jpeg'
    out_dir  = '/home/sahil/puzzle_rl/results/stage2_irregular/real_pieces_v2'
    pieces, orig = segment_pieces_v2(img_path, out_dir)

    # Grid of all pieces
    H, W = orig.shape[:2]
    cols = 4
    rows = (len(pieces) + cols - 1) // cols
    cell_w, cell_h = 300, 250
    canvas = np.ones((rows*cell_h, cols*cell_w, 3), dtype=np.uint8) * 240

    for idx, p in enumerate(pieces):
        row, col = idx // cols, idx % cols
        h, w = p['image'].shape[:2]
        scale = min((cell_w-20)/w, (cell_h-40)/h)
        rw, rh = max(int(w*scale),1), max(int(h*scale),1)
        resized = cv.resize(p['image'], (rw, rh))
        y_off = row*cell_h + 30
        x_off = col*cell_w + (cell_w-rw)//2
        canvas[y_off:y_off+rh, x_off:x_off+rw] = resized
        cv.putText(canvas, f'Piece {p["idx"]}',
                  (col*cell_w+10, row*cell_h+22),
                  cv.FONT_HERSHEY_SIMPLEX, 0.6, (50,50,50), 1)

    cv.imwrite(f'{out_dir}/all_pieces_grid.png', canvas)
    print("Saved grid")
