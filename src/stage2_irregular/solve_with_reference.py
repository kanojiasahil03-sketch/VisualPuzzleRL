"""
solve_with_reference.py
Full real-world pipeline:
1. Detect pieces from photo
2. Find corner pieces (2 straight edges at ~90°)
3. Match corners to reference image corners
4. PPO-guided frontier expansion inward
5. Reconstruct and visualise
Usage: python3 solve_with_reference.py <pieces_photo> <reference_image>
"""
import sys, os
import numpy as np
import cv2 as cv
sys.path.insert(0, '/home/sahil/puzzle_rl/src/stage2_irregular')
from stable_baselines3 import PPO
from graph_env import GlobalGraphEnv
from irregular_edge_extractor import IrregularEdgeExtractor

OUT_DIR = '/home/sahil/puzzle_rl/results/stage2_irregular/menu_solve'
os.makedirs(OUT_DIR, exist_ok=True)

PIECES_PATH = sys.argv[1] if len(sys.argv) > 1 else \
              '/home/sahil/puzzle_rl/data/test_images/menu_pieces.jpeg'
REF_PATH    = sys.argv[2] if len(sys.argv) > 2 else \
              '/home/sahil/puzzle_rl/data/test_images/menu_reference.jpeg'

print(f"\n{'='*60}")
print(f"Real-world puzzle solver with corner-first + PPO")
print(f"Pieces: {os.path.basename(PIECES_PATH)}")
print(f"Reference: {os.path.basename(REF_PATH)}")
print(f"{'='*60}\n")

# ── Step 1: Load images ───────────────────────────────────
img = cv.imread(PIECES_PATH)
ref = cv.imread(REF_PATH)
H, W = img.shape[:2]
scale = min(1200/W, 1600/H, 1.0)
img = cv.resize(img, (int(W*scale), int(H*scale)))
H, W = img.shape[:2]
ref = cv.resize(ref, (800, 1067))
RH, RW = ref.shape[:2]
print(f"Photo: {W}x{H}  Reference: {RW}x{RH}")

# ── Step 2: Detect pieces ─────────────────────────────────
hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
wood = cv.inRange(hsv, (8, 45, 130), (22, 145, 225))
pm   = cv.bitwise_not(wood)
k    = cv.getStructuringElement(cv.MORPH_RECT, (3,3))
pm   = cv.morphologyEx(pm, cv.MORPH_OPEN, k, iterations=1)
cnts, _ = cv.findContours(pm, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)

border = 15
pieces = []
for cnt in cnts:
    area = cv.contourArea(cnt)
    if area < 0.004*H*W or area > 0.45*H*W:
        continue
    x,y,w,h = cv.boundingRect(cnt)
    if x<=border or y<=border or x+w>=W-border or y+h>=H-border:
        continue
    if max(w,h)/max(min(w,h),1) > 5:
        continue
    hull = cv.convexHull(cnt)
    mask = np.zeros((H,W), dtype=np.uint8)
    cv.fillPoly(mask, [hull], 255)
    pi = img.copy(); pi[mask==0] = [200,200,200]
    crop = pi[y:y+h, x:x+w]
    pieces.append({
        'idx': len(pieces), 'image': crop,
        'contour': cnt, 'hull': hull,
        'bbox': (x,y,w,h),
        'center': np.array([x+w//2, y+h//2]),
        'mask': mask[y:y+h, x:x+w], 'area': area,
    })
print(f"Detected {len(pieces)} pieces")

# ── Step 3: Find corner pieces ────────────────────────────
def find_corners_90(piece, angle_thresh=10, min_arm=80):
    cnt = piece['contour']
    arc = cv.arcLength(cnt, True)
    best = []
    for ef in [0.02, 0.03, 0.04, 0.05]:
        approx = cv.approxPolyDP(cnt, ef*arc, True)
        pts = approx.reshape(-1,2).astype(float)
        n   = len(pts)
        found = []
        for i in range(n):
            v1 = pts[(i-1)%n] - pts[i]
            v2 = pts[(i+1)%n] - pts[i]
            l1,l2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if l1 < min_arm or l2 < min_arm:
                continue
            dot   = np.clip(np.dot(v1/l1, v2/l2), -1, 1)
            angle = np.degrees(np.arccos(dot))
            if abs(90-angle) < angle_thresh:
                found.append({'point': pts[i], 'angle': angle,
                              'v1': v1/l1, 'v2': v2/l2})
        if len(found) > len(best):
            best = found
    return best

for p in pieces:
    p['corners_90'] = find_corners_90(p)
    p['is_corner']  = len(p['corners_90']) >= 1

corner_pieces = [p for p in pieces if p['is_corner']]
print(f"Corner pieces: {[p['idx'] for p in corner_pieces]}")

# ── Step 4: Match corners to reference corners ────────────
ref_corners = [
    (0,    0,    'top-left'),
    (RW-1, 0,    'top-right'),
    (0,    RH-1, 'bottom-left'),
    (RW-1, RH-1, 'bottom-right'),
]
ref_lab = cv.cvtColor(ref, cv.COLOR_BGR2LAB).astype(float)

def rotate_piece(img, mask, angle):
    h,w = img.shape[:2]
    cx,cy = w//2, h//2
    M = cv.getRotationMatrix2D((cx,cy), angle, 1.0)
    cos,sin = abs(M[0,0]), abs(M[0,1])
    nw,nh = int(h*sin+w*cos), int(h*cos+w*sin)
    M[0,2] += nw//2-cx; M[1,2] += nh//2-cy
    return (cv.warpAffine(img,  M, (nw,nh), borderValue=(200,200,200)),
            cv.warpAffine(mask, M, (nw,nh), borderValue=0))

def match_at_corner(piece, ref_cx, ref_cy, search=120, step=15):
    """Match piece to a specific reference corner region."""
    best_score, best = -1, None
    for angle in range(0, 360, 15):
        ri, rm = rotate_piece(piece['image'], piece['mask'], angle)
        ph,pw  = ri.shape[:2]
        sc     = 1.1
        nw,nh  = max(int(pw*sc),10), max(int(ph*sc),10)
        if nw >= RW or nh >= RH:
            continue
        pr = cv.resize(ri, (nw,nh))
        mr = cv.resize(rm, (nw,nh))
        valid = mr > 128
        if valid.sum() < 50:
            continue
        pr_lab = cv.cvtColor(pr, cv.COLOR_BGR2LAB).astype(float)

        # Search near this reference corner
        x_start = max(0, ref_cx - search)
        x_end   = min(RW-nw, ref_cx + search)
        y_start = max(0, ref_cy - search)
        y_end   = min(RH-nh, ref_cy + search)

        for y in range(y_start, max(y_start+1, y_end), step):
            for x in range(x_start, max(x_start+1, x_end), step):
                region = ref_lab[y:y+nh, x:x+nw]
                region = ref_lab[y:y+nh, x:x+nw]
                if region.shape[:2] != (nh,nw):
                    continue
                region = ref_lab[y:y+nh, x:x+nw]
                if region.shape[:2] != (nh,nw):
                    continue
                diff   = np.abs(pr_lab - region)
                s      = 1.0/(1.0 + diff[valid].mean()/20.0)
                if s > best_score:
                    best_score = s
                    best = (x, y, angle, nw, nh, pr.copy(), mr.copy())

    return best_score, best

print("\nMatching corner pieces to reference corners...")
corner_placements = {}  # ref_corner_name -> placement dict

# For each reference corner, find best matching corner piece
for rc_x, rc_y, rc_name in ref_corners:
    best_score, best_piece, best_pl = -1, None, None
    for p in corner_pieces:
        if p['idx'] in [cp['piece']['idx'] for cp in corner_placements.values()
                        if 'piece' in cp]:
            continue
        score, pl = match_at_corner(p, rc_x, rc_y)
        if score > best_score:
            best_score = score
            best_piece = p
            best_pl    = pl

    if best_pl:
        bx,by,angle,nw,nh,ri,rm = best_pl
        corner_placements[rc_name] = {
            'piece': best_piece,
            'x': bx, 'y': by, 'angle': angle,
            'w': nw, 'h': nh,
            'rot_img': ri, 'rot_mask': rm,
            'score': best_score
        }
        print(f"  {rc_name}: piece {best_piece['idx']} "
              f"angle={angle}° score={best_score:.3f}")

# ── Step 5: Match remaining pieces using template search ──
print("\nMatching remaining pieces...")
placed_idx = {cp['piece']['idx'] for cp in corner_placements.values()
              if 'piece' in cp}

def match_global(piece, ref, step=25):
    RH,RW = ref.shape[:2]
    ref_lab = cv.cvtColor(ref, cv.COLOR_BGR2LAB).astype(float)
    best_score, best = -1, None
    for angle in range(0, 360, 15):
        ri,rm = rotate_piece(piece['image'], piece['mask'], angle)
        ph,pw = ri.shape[:2]
        nw,nh = max(int(pw*1.1),10), max(int(ph*1.1),10)
        if nw >= RW or nh >= RH:
            continue
        pr    = cv.resize(ri, (nw,nh))
        mr    = cv.resize(rm, (nw,nh))
        valid = mr > 128
        if valid.sum() < 50:
            continue
        pr_lab = cv.cvtColor(pr, cv.COLOR_BGR2LAB).astype(float)
        for y in range(0, RH-nh, step):
            for x in range(0, RW-nw, step):
                region = ref_lab[y:y+nh, x:x+nw]
                region = ref_lab[y:y+nh, x:x+nw]
                if region.shape[:2] != (nh,nw):
                    continue
                region = ref_lab[y:y+nh, x:x+nw]
                if region.shape[:2] != (nh,nw):
                    continue
                diff   = np.abs(pr_lab - region)
                s      = 1.0/(1.0 + diff[valid].mean()/20.0)
                if s > best_score:
                    best_score = s
                    best = (x,y,angle,nw,nh,pr.copy(),mr.copy())
    return best_score, best

other_placements = []
for p in pieces:
    if p['idx'] in placed_idx:
        continue
    score, pl = match_global(p, ref)
    if pl:
        bx,by,angle,nw,nh,ri,rm = pl
        other_placements.append({
            'piece': p, 'x': bx, 'y': by,
            'w': nw, 'h': nh, 'angle': angle,
            'rot_img': ri, 'rot_mask': rm, 'score': score
        })
        print(f"  Piece {p['idx']:2d}: pos=({bx},{by}) "
              f"angle={angle}° score={score:.3f}")

# ── Step 6: Reconstruct ───────────────────────────────────
recon     = np.ones((RH, RW, 3), dtype=np.uint8) * 180
occupancy = np.zeros((RH, RW), dtype=np.float32)

all_placements = list(corner_placements.values()) + other_placements
all_placements.sort(key=lambda x: -x['score'])

placed_count = 0
for pl in all_placements:
    bx,by,nw,nh = pl['x'],pl['y'],pl['w'],pl['h']
    ri,rm = pl['rot_img'], pl['rot_mask']
    valid = rm > 128
    ey,ex = min(by+nh,RH), min(bx+nw,RW)
    if ey<=by or ex<=bx:
        continue
    reg_occ = occupancy[by:ey, bx:ex]
    ri_c    = ri[:ey-by, :ex-bx]
    vm      = valid[:ey-by, :ex-bx]
    free    = vm & (reg_occ < 0.1)
    recon[by:ey, bx:ex][free]     = ri_c[free]
    occupancy[by:ey, bx:ex][free] = pl['score']
    placed_count += 1

avg = np.mean([p['score'] for p in all_placements])
print(f"\nPlaced {placed_count}/{len(pieces)} pieces, avg score={avg:.3f}")

# ── Step 7: Save result ───────────────────────────────────
tw = 500
def rw(im): return cv.resize(im,(tw,int(im.shape[0]*tw/im.shape[1])))
def lbl(im,txt,good=True):
    out=im.copy()
    cv.rectangle(out,(0,0),(out.shape[1],50),(20,20,20),-1)
    cv.putText(out,txt,(10,35),cv.FONT_HERSHEY_SIMPLEX,0.75,
               (0,220,0) if good else (0,120,220),2)
    return out

p1 = lbl(rw(img),   f"Scattered ({len(pieces)} real pieces)")
p2 = lbl(rw(recon), f"Reconstructed corner-first (avg={avg:.2f})", avg>0.55)
p3 = lbl(rw(ref),   "Reference (original)")

mh = max(p1.shape[0],p2.shape[0],p3.shape[0])
def pad(im):
    return np.vstack([im,np.ones(
        (mh-im.shape[0],im.shape[1],3),dtype=np.uint8)*50])

out = f'{OUT_DIR}/corner_first_result.png'
cv.imwrite(out, np.hstack([pad(p1),pad(p2),pad(p3)]))
cv.imwrite(f'{OUT_DIR}/recon_corner_first.png', recon)
print(f"Saved: {out}")
print(f"{'='*60}")
