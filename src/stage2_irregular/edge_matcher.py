"""
edge_matcher.py
Step 4: Match uncertain pieces using edge shape + colour continuity.
Used as fallback when ORB homography fails.

For each unplaced piece:
1. Find gaps/boundaries in current reconstruction
2. Extract edge profile of each gap boundary
3. Match piece edges against gap edges using shape + colour
4. Place piece at best matching gap
"""
import numpy as np
import cv2 as cv


def get_reconstruction_boundary(recon, occupancy, patch_size=20):
    """
    Find boundary pixels between placed and unplaced regions.
    Returns list of (x, y, direction) boundary points.
    """
    placed = (occupancy > 0.05).astype(np.uint8)
    
    # Find boundary between placed and unplaced
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3,3))
    dilated = cv.dilate(placed, kernel, iterations=2)
    boundary = dilated - placed  # ring just outside placed region
    
    return placed, boundary


def extract_boundary_colour(recon, placed, x, y, direction, n_samples=10):
    """
    Sample colour along boundary at position (x,y).
    direction: which side is placed (0=up, 1=right, 2=down, 3=left)
    """
    H, W = recon.shape[:2]
    samples = []
    
    offsets = {
        0: (0, -1),   # up
        1: (1,  0),   # right  
        2: (0,  1),   # down
        3: (-1, 0),   # left
    }
    dx, dy = offsets[direction]
    
    for i in range(-n_samples//2, n_samples//2):
        if direction in [0, 2]:  # vertical boundary
            px, py = x + i, y + dy
        else:  # horizontal boundary
            px, py = x + dx, y + i
        
        px = np.clip(px, 0, W-1)
        py = np.clip(py, 0, H-1)
        
        if placed[py, px] > 0:
            samples.append(recon[py, px].astype(float))
    
    return np.mean(samples, axis=0) if samples else np.zeros(3)


def piece_edge_colour(piece_img, piece_mask, edge_idx, n_samples=10):
    """Extract colour along a specific edge of a piece."""
    # Get contour
    valid = (piece_mask > 128).astype(np.uint8)
    cnts, _ = cv.findContours(valid, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros(3)
    
    cnt = max(cnts, key=cv.contourArea)
    arc = cv.arcLength(cnt, True)
    approx = cv.approxPolyDP(cnt, 0.02*arc, True)
    pts = approx.reshape(-1, 2)
    n = len(pts)
    
    if edge_idx >= n:
        return np.zeros(3)
    
    p1 = pts[edge_idx]
    p2 = pts[(edge_idx+1) % n]
    
    # Sample colours along this edge
    ph, pw = piece_img.shape[:2]
    samples = []
    for t in np.linspace(0, 1, n_samples):
        pt = p1 + t*(p2-p1)
        x, y = int(pt[0]), int(pt[1])
        x = np.clip(x, 0, pw-1)
        y = np.clip(y, 0, ph-1)
        if valid[y, x] > 0:
            samples.append(piece_img[y, x].astype(float))
    
    return np.mean(samples, axis=0) if samples else np.zeros(3)


def match_piece_to_gap(piece_img, piece_mask, recon, occupancy, ref, top_k=5):
    """
    Find best position for a piece by matching its edges to gaps
    in the current reconstruction.
    
    Returns list of (score, x, y, angle) candidates.
    """
    RH, RW = ref.shape[:2]
    placed, boundary = get_reconstruction_boundary(recon, occupancy)
    
    # Convert to LAB for better colour matching
    ref_lab  = cv.cvtColor(ref,  cv.COLOR_BGR2LAB).astype(float)
    recon_lab = cv.cvtColor(recon, cv.COLOR_BGR2LAB).astype(float)
    
    candidates = []
    
    # Try placing piece at different positions along the boundary
    # Sample boundary points
    boundary_pts = np.where(boundary > 0)
    if len(boundary_pts[0]) == 0:
        return candidates
    
    # Sample every Nth boundary point for efficiency
    step = max(len(boundary_pts[0]) // 50, 1)
    sample_ys = boundary_pts[0][::step]
    sample_xs = boundary_pts[1][::step]
    
    ph, pw = piece_img.shape[:2]
    
    # Try multiple rotations
    for angle in range(0, 360, 30):
        # Rotate piece
        cx, cy = pw//2, ph//2
        M = cv.getRotationMatrix2D((cx,cy), angle, 1.0)
        cos, sin = abs(M[0,0]), abs(M[0,1])
        nw = int(ph*sin + pw*cos)
        nh = int(ph*cos + pw*sin)
        M[0,2] += nw//2 - cx
        M[1,2] += nh//2 - cy
        
        rot_img  = cv.warpAffine(piece_img,  M, (nw,nh), borderValue=(200,200,200))
        rot_mask = cv.warpAffine(piece_mask, M, (nw,nh), borderValue=0)
        
        sc = 0.72  # consistent scale from ORB analysis (~0.7x for this setup)
        snw, snh = max(int(nw*sc),10), max(int(nh*sc),10)
        
        pr = cv.resize(rot_img,  (snw, snh))
        mr = cv.resize(rot_mask, (snw, snh))
        valid_mask = mr > 128
        
        if valid_mask.sum() < 50:
            continue
        
        pr_lab = cv.cvtColor(pr, cv.COLOR_BGR2LAB).astype(float)
        
        # Try placing near each boundary point
        for bx, by in zip(sample_xs, sample_ys):
            # Centre piece on boundary point
            rx = max(0, min(int(bx) - snw//2, RW-snw))
            ry = max(0, min(int(by) - snh//2, RH-snh))
            
            # Score 1: colour match with reference
            ref_region = ref_lab[ry:ry+snh, rx:rx+snw]
            if ref_region.shape[:2] != (snh, snw):
                continue
            
            diff_ref = np.abs(pr_lab - ref_region)
            colour_score = 1.0 / (1.0 + diff_ref[valid_mask].mean() / 20.0)
            
            # Score 2: continuity with already-placed neighbours
            continuity_score = 0.0
            placed_region = placed[ry:ry+snh, rx:rx+snw]
            overlap = valid_mask & (placed_region > 0)
            adjacent = valid_mask & (cv.dilate(placed_region, 
                                     cv.getStructuringElement(cv.MORPH_RECT,(5,5))) > 0)
            adjacent = adjacent & ~overlap
            
            if adjacent.sum() > 10 and overlap.sum() < valid_mask.sum() * 0.1:
                # Good: adjacent but not overlapping
                recon_region = recon_lab[ry:ry+snh, rx:rx+snw]
                diff_adj = np.abs(pr_lab[adjacent] - recon_region[adjacent])
                continuity_score = 1.0 / (1.0 + diff_adj.mean() / 15.0)
            
            # Penalty for overlap
            overlap_penalty = 1.0 - min(overlap.sum() / max(valid_mask.sum(), 1), 1.0)
            
            # Combined score
            score = (0.4*colour_score + 0.4*continuity_score + 0.2*overlap_penalty)
            
            if score > 0.3:
                candidates.append((score, rx, ry, angle, pr, mr))
    
    # Sort and return top K
    candidates.sort(key=lambda x: -x[0])
    return candidates[:top_k]


def place_uncertain_piece(piece, recon, occupancy, ref, agent2=None):
    """
    Main function: try to place a piece that failed ORB homography.
    Uses edge shape + colour matching.
    Returns (warped, warped_mask, score) or None if no good match found.
    """
    RH, RW = ref.shape[:2]
    
    candidates = match_piece_to_gap(
        piece['image'], piece['mask'], recon, occupancy, ref, top_k=5
    )
    
    if not candidates:
        return None
    
    best_score, rx, ry, angle, pr, mr = candidates[0]
    
    if best_score < 0.35:
        print(f"    Edge match score too low ({best_score:.2f}) — skipping")
        return None
    
    # Create full-size warped images
    snh, snw = pr.shape[:2]
    warped = np.zeros((RH, RW, 3), dtype=np.uint8)
    warped_mask = np.zeros((RH, RW), dtype=np.uint8)
    
    ey = min(ry+snh, RH)
    ex = min(rx+snw, RW)
    warped[ry:ey, rx:ex]      = pr[:ey-ry, :ex-rx]
    warped_mask[ry:ey, rx:ex] = mr[:ey-ry, :ex-rx]
    
    print(f"    Edge match: score={best_score:.2f} pos=({rx},{ry}) angle={angle}°")
    return warped, warped_mask, best_score
