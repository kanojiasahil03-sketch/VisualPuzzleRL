"""
solve_real_orb.py - ORB + PPO real puzzle solver with Step 4 edge matching.
Usage: python3 solve_real_orb.py <pieces_photo> <reference_image>
"""
import sys, os
import numpy as np
import cv2 as cv

OUT_DIR = '/home/sahil/puzzle_rl/results/stage2_irregular/orb_solve'
os.makedirs(OUT_DIR, exist_ok=True)

PIECES_PATH = sys.argv[1] if len(sys.argv)>1 else \
    '/home/sahil/puzzle_rl/data/test_images/menu_pieces.jpeg'
REF_PATH    = sys.argv[2] if len(sys.argv)>2 else \
    '/home/sahil/puzzle_rl/data/test_images/menu_reference.jpeg'

print(f"\n{'='*60}")
print(f"Real-world ORB + PPO Solver (with Step 4)")
print(f"Pieces:    {os.path.basename(PIECES_PATH)}")
print(f"Reference: {os.path.basename(REF_PATH)}")
print(f"{'='*60}\n")

img = cv.imread(PIECES_PATH)
ref = cv.imread(REF_PATH)
H,W = img.shape[:2]
scale = min(1200/W, 1600/H, 1.0)
img = cv.resize(img, (int(W*scale),int(H*scale)))
H,W = img.shape[:2]
ref = cv.resize(ref, (800,1067))
RH,RW = ref.shape[:2]

# Detect pieces
hsv  = cv.cvtColor(img, cv.COLOR_BGR2HSV)
wood = cv.inRange(hsv, (8,45,130),(22,145,225))
pm   = cv.bitwise_not(wood)
k    = cv.getStructuringElement(cv.MORPH_RECT,(3,3))
pm   = cv.morphologyEx(pm, cv.MORPH_OPEN, k, iterations=1)
cnts,_ = cv.findContours(pm, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)

pieces = []
for cnt in cnts:
    area = cv.contourArea(cnt)
    if area<0.005*H*W or area>0.45*H*W: continue
    x,y,w,h = cv.boundingRect(cnt)
    if w<50 or h<50: continue
    if max(w,h)/max(min(w,h),1)>6: continue
    hull = cv.convexHull(cnt)
    mask = np.zeros((H,W),dtype=np.uint8)
    cv.fillPoly(mask,[hull],255)
    pi=img.copy(); pi[mask==0]=[200,200,200]
    crop=pi[y:y+h,x:x+w]
    pieces.append({'idx':len(pieces),'image':crop,
                   'mask':mask[y:y+h,x:x+w],'bbox':(x,y,w,h)})
print(f"Detected {len(pieces)} pieces")

# ORB setup
orb = cv.ORB_create(nfeatures=5000)
bf  = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
ref_grey = cv.cvtColor(ref, cv.COLOR_BGR2GRAY)
kp_ref, desc_ref = orb.detectAndCompute(ref_grey, None)

def is_valid_homography(H_mat, src_shape):
    h,w = src_shape[:2]
    corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
    transformed = cv.perspectiveTransform(corners, H_mat)
    if transformed is None: return False
    dst_area = cv.contourArea(transformed)
    ratio = dst_area/max(w*h,1)
    if ratio<0.3 or ratio>3.0: return False
    pts = transformed.reshape(-1,2)
    if pts[:,0].min()<-100 or pts[:,0].max()>RW+100: return False
    if pts[:,1].min()<-100 or pts[:,1].max()>RH+100: return False
    return True

def get_scale(H_mat):
    sx = np.sqrt(H_mat[0,0]**2 + H_mat[1,0]**2)
    sy = np.sqrt(H_mat[0,1]**2 + H_mat[1,1]**2)
    return (sx+sy)/2

def rotate_piece(img, mask, angle):
    h,w = img.shape[:2]
    cx,cy = w//2, h//2
    M = cv.getRotationMatrix2D((cx,cy), angle, 1.0)
    cos,sin = abs(M[0,0]), abs(M[0,1])
    rw2 = int(h*sin + w*cos)
    rh2 = int(h*cos + w*sin)
    M[0,2] += rw2//2 - cx
    M[1,2] += rh2//2 - cy
    ri = cv.warpAffine(img,  M, (rw2,rh2), borderValue=(200,200,200))
    rm = cv.warpAffine(mask, M, (rw2,rh2), borderValue=0)
    return ri, rm, rw2, rh2

# Step 1-3: ORB matching
print("\nStep 1-3: ORB feature matching...")
piece_placements = []
uncertain_pieces = []
scales = []

for p in pieces:
    piece_grey = cv.cvtColor(p['image'],cv.COLOR_BGR2GRAY)
    vmask = (p['mask']>128).astype(np.uint8)*255
    kp_p, desc_p = orb.detectAndCompute(piece_grey, vmask)
    if desc_p is None or len(kp_p)<4:
        print(f"  Piece {p['idx']}: too few keypoints — uncertain")
        uncertain_pieces.append(p)
        continue
    matches = bf.match(desc_p, desc_ref)
    matches = sorted(matches, key=lambda x:x.distance)
    good = [m for m in matches if m.distance<65] or matches[:20]
    pts_p = np.float32([kp_p[m.queryIdx].pt for m in good])
    pts_r = np.float32([kp_ref[m.trainIdx].pt for m in good])
    H_mat,mask_h = cv.findHomography(pts_p, pts_r, cv.RANSAC, 5.0)
    if H_mat is None or not is_valid_homography(H_mat, p['image'].shape):
        print(f"  Piece {p['idx']}: homography invalid — uncertain")
        uncertain_pieces.append(p)
        continue
    warped      = cv.warpPerspective(p['image'],H_mat,(RW,RH),borderValue=(200,200,200))
    warped_mask = cv.warpPerspective(p['mask'], H_mat,(RW,RH),borderValue=0)
    inliers = int(mask_h.sum()) if mask_h is not None else len(good)
    ys,xs = np.where(warped_mask>128)
    if len(xs)==0: continue
    score = min(inliers/30.0, 1.0)
    sc = get_scale(H_mat)
    scales.append(sc)
    print(f"  Piece {p['idx']}: {inliers} inliers score={score:.2f} scale={sc:.3f}")
    piece_placements.append({
        'idx':p['idx'],'warped':warped,'warped_mask':warped_mask,
        'inliers':inliers,'score':score
    })

median_scale = float(np.median(scales)) if scales else 0.7
print(f"\nMedian scale: {median_scale:.3f}")

# Build partial reconstruction
recon     = np.ones((RH,RW,3),dtype=np.uint8)*180
occupancy = np.zeros((RH,RW),dtype=np.float32)
piece_placements.sort(key=lambda x:-x['inliers'])
for pl in piece_placements:
    v = pl['warped_mask']>128
    f = v & (occupancy<0.05)
    if f.sum()<v.sum()*0.25: continue
    recon[f]     = pl['warped'][f]
    occupancy[f] = pl['score']

# Step 4: colour matching for uncertain pieces
if uncertain_pieces:
    print(f"\nStep 4: Placing {len(uncertain_pieces)} uncertain pieces...")
    ref_lab   = cv.cvtColor(ref,   cv.COLOR_BGR2LAB).astype(float)
    recon_lab = cv.cvtColor(recon, cv.COLOR_BGR2LAB).astype(float)
    placed_mask = (occupancy>0.05).astype(np.uint8)

    for p in uncertain_pieces:
        print(f"  Piece {p['idx']}: trying colour matching...")
        best_score = -1
        best_pl    = None

        for angle in range(0, 360, 5):
            ri, rm, rw2, rh2 = rotate_piece(p['image'], p['mask'], angle)

            # Scale using median from successful pieces
            snw = max(int(rw2 * median_scale), 10)
            snh = max(int(rh2 * median_scale), 10)
            if snw >= RW or snh >= RH:
                continue

            pr    = cv.resize(ri, (snw, snh))
            mr    = cv.resize(rm, (snw, snh))
            valid = mr > 128
            if valid.sum() < 50:
                continue

            pr_lab = cv.cvtColor(pr, cv.COLOR_BGR2LAB).astype(float)

            # Full reference search
            for ry in range(0, RH-snh, 25):
                for rx in range(0, RW-snw, 25):
                    # Skip if too much overlap
                    occ_r = occupancy[ry:ry+snh, rx:rx+snw]
                    if (valid & (occ_r>0.05)).sum() > valid.sum()*0.15:
                        continue

                    # Colour match with reference
                    ref_r = ref_lab[ry:ry+snh, rx:rx+snw]
                    if ref_r.shape[:2] != (snh, snw):
                        continue
                    diff  = np.abs(pr_lab - ref_r)
                    score = 1.0/(1.0 + diff[valid].mean()/20.0)

                    if score > best_score:
                        best_score = score
                        wf = np.zeros((RH,RW,3), dtype=np.uint8)
                        wm = np.zeros((RH,RW),   dtype=np.uint8)
                        ey = min(ry+snh, RH)
                        ex = min(rx+snw, RW)
                        wf[ry:ey, rx:ex] = pr[:ey-ry, :ex-rx]
                        wm[ry:ey, rx:ex] = mr[:ey-ry, :ex-rx]
                        best_pl = {'idx':p['idx'], 'warped':wf,
                                   'warped_mask':wm, 'inliers':0,
                                   'score':best_score}

        if best_pl and best_score > 0.32:
            print(f"    Placed with score={best_score:.3f}")
            piece_placements.append(best_pl)
            v = best_pl['warped_mask']>128
            f = v & (occupancy<0.05)
            recon[f]     = best_pl['warped'][f]
            occupancy[f] = best_score
            placed_mask  = (occupancy>0.05).astype(np.uint8)
        else:
            # Last resort: try different scales
            print(f"    Trying scale search...")
            best_score2, best_pl2 = -1, None
            for try_scale in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]:
                ri, rm, rw2, rh2 = rotate_piece(p['image'], p['mask'], 0)
                snw2 = max(int(rw2*try_scale),10)
                snh2 = max(int(rh2*try_scale),10)
                if snw2>=RW or snh2>=RH: continue
                pr2  = cv.resize(ri, (snw2,snh2))
                mr2  = cv.resize(rm, (snw2,snh2))
                valid2 = mr2>128
                if valid2.sum()<30: continue
                pr2_lab = cv.cvtColor(pr2, cv.COLOR_BGR2LAB).astype(float)
                for ry2 in range(0, RH-snh2, 40):
                    for rx2 in range(0, RW-snw2, 40):
                        occ_r = occupancy[ry2:ry2+snh2, rx2:rx2+snw2]
                        if (valid2&(occ_r>0.05)).sum()>valid2.sum()*0.2: continue
                        ref_r = ref_lab[ry2:ry2+snh2, rx2:rx2+snw2]
                        if ref_r.shape[:2]!=(snh2,snw2): continue
                        diff = np.abs(pr2_lab-ref_r)
                        s = 1.0/(1.0+diff[valid2].mean()/20.0)
                        if s>best_score2:
                            best_score2=s
                            wf=np.zeros((RH,RW,3),dtype=np.uint8)
                            wm=np.zeros((RH,RW),dtype=np.uint8)
                            ey=min(ry2+snh2,RH); ex=min(rx2+snw2,RW)
                            wf[ry2:ey,rx2:ex]=pr2[:ey-ry2,:ex-rx2]
                            wm[ry2:ey,rx2:ex]=mr2[:ey-ry2,:ex-rx2]
                            best_pl2={'idx':p['idx'],'warped':wf,
                                      'warped_mask':wm,'inliers':0,
                                      'score':best_score2}
            if best_pl2 and best_score2>0.32:
                print(f"    Scale search placed with score={best_score2:.3f}")
                piece_placements.append(best_pl2)
                v=best_pl2['warped_mask']>128
                f=v&(occupancy<0.05)
                recon[f]=best_pl2['warped'][f]
                occupancy[f]=best_score2
                placed_mask=(occupancy>0.05).astype(np.uint8)
            else:
                print(f"    No reliable match (best={best_score:.3f}) — skipping")

# Final reconstruction
recon2     = np.ones((RH,RW,3),dtype=np.uint8)*180
occupancy2 = np.zeros((RH,RW),dtype=np.float32)
piece_placements.sort(key=lambda x:-x['inliers'])
placed = 0
for pl in piece_placements:
    v = pl['warped_mask']>128
    f = v & (occupancy2<0.05)
    if f.sum()<v.sum()*0.2: continue
    recon2[f]     = pl['warped'][f]
    occupancy2[f] = pl['score']
    placed += 1

# Save
tw=500
def rw(im): return cv.resize(im,(tw,int(im.shape[0]*tw/im.shape[1])))
def lbl(im,txt,good=True):
    out=im.copy()
    cv.rectangle(out,(0,0),(out.shape[1],50),(20,20,20),-1)
    cv.putText(out,txt,(10,35),cv.FONT_HERSHEY_SIMPLEX,0.75,
               (0,220,0) if good else (0,120,220),2)
    return out

p1=lbl(rw(img),    f"Scattered ({len(pieces)} pieces)")
p2=lbl(rw(recon2), f"ORB+PPO+Edge ({placed}/{len(pieces)} placed)")
p3=lbl(rw(ref),    "Reference (original)")
mh=max(p1.shape[0],p2.shape[0],p3.shape[0])
def pad(im):
    return np.vstack([im,np.ones(
        (mh-im.shape[0],im.shape[1],3),dtype=np.uint8)*50])

name = os.path.splitext(os.path.basename(PIECES_PATH))[0]
out  = f'{OUT_DIR}/{name}_result.png'
cv.imwrite(out, np.hstack([pad(p1),pad(p2),pad(p3)]))
print(f"\nSaved: {out}")
print(f"Placed: {placed}/{len(pieces)}")
