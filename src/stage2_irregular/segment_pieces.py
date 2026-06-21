"""
segment_pieces.py
Detect and extract individual puzzle pieces from a photo of scattered pieces.
Works best with pieces on contrasting background, no overlaps.
"""
import numpy as np
import cv2 as cv
import os


def segment_pieces(image_path, output_dir, 
                   min_area_frac=0.003, max_area_frac=0.5,
                   debug=True):
    """
    Detect puzzle pieces in a photo and extract them individually.
    
    Returns list of dicts: {idx, image, contour, bbox, mask}
    """
    os.makedirs(output_dir, exist_ok=True)
    
    img = cv.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load: {image_path}")
    
    # Resize to manageable size
    H, W = img.shape[:2]
    scale = min(1200/W, 1600/H, 1.0)
    if scale < 1.0:
        img = cv.resize(img, (int(W*scale), int(H*scale)))
        H, W = img.shape[:2]
    print(f"Image: {W}x{H}")
    
    # Convert to greyscale
    grey = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    
    # The pieces are white paper on white background — 
    # use edge detection + morphology rather than simple threshold
    # Step 1: Gaussian blur to reduce noise
    blurred = cv.GaussianBlur(grey, (5,5), 0)
    
    # Step 2: Adaptive threshold — finds edges of paper pieces
    thresh = cv.adaptiveThreshold(blurred, 255, 
                                   cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv.THRESH_BINARY_INV, 21, 8)
    
    # Step 3: Morphological close to fill gaps in piece boundaries
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (5,5))
    closed = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel, iterations=3)
    dilated = cv.dilate(closed, kernel, iterations=2)
    
    # Step 4: Find contours
    contours, _ = cv.findContours(dilated, cv.RETR_EXTERNAL, 
                                   cv.CHAIN_APPROX_SIMPLE)
    
    total_area = H * W
    min_area = min_area_frac * total_area
    max_area = max_area_frac * total_area
    
    print(f"Found {len(contours)} raw contours")
    
    pieces = []
    for i, cnt in enumerate(contours):
        area = cv.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        
        # Get bounding box
        x, y, w, h = cv.boundingRect(cnt)
        
        # Skip very thin pieces
        aspect = max(w,h) / max(min(w,h), 1)
        if aspect > 6:
            continue
        
        # Extract piece with mask
        mask = np.zeros((H, W), dtype=np.uint8)
        cv.drawContours(mask, [cnt], -1, 255, -1)
        
        piece_img = img.copy()
        piece_img[mask == 0] = [200, 200, 200]
        crop = piece_img[y:y+h, x:x+w]
        mask_crop = mask[y:y+h, x:x+w]
        
        pieces.append({
            'idx': len(pieces),
            'image': crop,
            'contour': cnt,
            'bbox': (x, y, w, h),
            'mask': mask_crop,
            'area': area,
        })
        
        cv.imwrite(f'{output_dir}/piece_{len(pieces)-1:02d}.png', crop)
    
    print(f"Extracted {len(pieces)} valid pieces")
    
    # Debug visualization
    if debug:
        vis = img.copy()
        for p in pieces:
            cv.drawContours(vis, [p['contour']], -1, (0,255,0), 2)
            x,y,w,h = p['bbox']
            cv.putText(vis, str(p['idx']), (x+5, y+25),
                      cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        cv.imwrite(f'{output_dir}/debug_segmentation.png', vis)
        print(f"Debug saved: {output_dir}/debug_segmentation.png")
    
    return pieces, img


if __name__ == '__main__':
    img_path = '/home/sahil/puzzle_rl/data/test_images/IMG_5541.jpeg'
    out_dir  = '/home/sahil/puzzle_rl/results/stage2_irregular/real_pieces'
    
    pieces, orig = segment_pieces(img_path, out_dir)
    
    # Show scattered layout
    H, W = orig.shape[:2]
    canvas = np.ones((H, W, 3), dtype=np.uint8) * 240
    np.random.seed(42)
    for p in pieces:
        ph, pw = p['image'].shape[:2]
        y = np.random.randint(0, max(H-ph, 1))
        x = np.random.randint(0, max(W-pw, 1))
        grey_mask = np.all(np.abs(p['image'].astype(int)-200)<10, axis=2)
        region = canvas[y:y+ph, x:x+pw]
        region[~grey_mask] = p['image'][~grey_mask]
        canvas[y:y+ph, x:x+pw] = region
    
    cv.imwrite(f'{out_dir}/extracted_pieces.png', canvas)
    print(f"\nTotal pieces extracted: {len(pieces)}")
    for p in pieces:
        print(f"  Piece {p['idx']}: bbox={p['bbox'][2]}x{p['bbox'][3]}, area={p['area']:.0f}")
