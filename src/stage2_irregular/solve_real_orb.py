"""
solve_real_orb.py
Real-world puzzle solver using ORB feature matching + PPO Agent 2.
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
print(f"Real-world ORB + PPO Solver")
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
    if area<0.015*H*W or area>0.45*H*W: continue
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

# ORB feature matching
orb = cv.ORB_create(nfeatures=3000)
bf  = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
ref_grey = cv.cvtColor(ref, cv.COLOR_BGR2GRAY)
kp_ref, desc_ref = orb.detectAndCompute(ref_grey, None)

def is_valid_homography(H_mat, src_shape, relaxed=False):
    h,w = src_shape[:2]
    corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
    transformed = cv.perspectiveTransform(corners, H_mat)
    if transformed is None: return False
    dst_area = cv.contourArea(transformed)
    ratio = dst_area/max(w*h,1)
    if relaxed:
        if ratio<0.15 or ratio>5.0: return False
    else:
        if ratio<0.3 or ratio>3.0: return False
    pts = transformed.reshape(-1,2)
    margin = 400 if relaxed else 100
    if pts[:,0].min()<-margin or pts[:,0].max()>RW+margin: return False
    if pts[:,1].min()<-margin or pts[:,1].max()>RH+margin: return False
    return True

print("\nMatching pieces to reference...")
piece_placements = []
for p in pieces:
    piece_grey = cv.cvtColor(p['image'],cv.COLOR_BGR2GRAY)
    vmask = (p['mask']>128).astype(np.uint8)*255
    kp_p, desc_p = orb.detectAndCompute(piece_grey, vmask)
    if desc_p is None or len(kp_p)<4:
        print(f"  Piece {p['idx']}: too few keypoints")
        continue
    matches = bf.match(desc_p, desc_ref)
    matches = sorted(matches, key=lambda x:x.distance)
    good = [m for m in matches if m.distance<60] or matches[:15]
    pts_p = np.float32([kp_p[m.queryIdx].pt for m in good])
    pts_r = np.float32([kp_ref[m.trainIdx].pt for m in good])
    H_mat,mask_h = cv.findHomography(pts_p, pts_r, cv.RANSAC, 5.0)
    if H_mat is None:
        print(f"  Piece {p['idx']}: homography failed — using keypoint voting")
        H_mat = None

    relaxed = False
    valid_h = False
    if H_mat is not None:
        valid_h = is_valid_homography(H_mat, p['image'].shape, relaxed=False)
        if not valid_h:
            valid_h = is_valid_homography(H_mat, p['image'].shape, relaxed=True)
            relaxed = True

    # Fallback: use median keypoint location in reference
    if not valid_h:
        print(f"  Piece {p['idx']}: homography invalid — using keypoint voting fallback")
        # Find where matched keypoints cluster in reference
        ref_pts = np.float32([kp_ref[m.trainIdx].pt for m in good[:30]])
        cx = int(np.median(ref_pts[:,0]))
        cy = int(np.median(ref_pts[:,1]))
        ph,pw = p['image'].shape[:2]
        # Scale piece to ~10% of reference
        sc = min(RW*0.35/pw, RH*0.35/ph, 1.0)
        nw,nh = max(int(pw*sc),10), max(int(ph*sc),10)
        # Place centred on cluster
        rx = max(0, min(cx-nw//2, RW-nw))
        ry = max(0, min(cy-nh//2, RH-nh))
        pr = cv.resize(p['image'], (nw,nh))
        mr = cv.resize(p['mask'],  (nw,nh))
        # Create full-size warped image
        warped = np.zeros((RH,RW,3), dtype=np.uint8)
        warped_mask = np.zeros((RH,RW), dtype=np.uint8)
        warped[ry:ry+nh, rx:rx+nw] = pr
        warped_mask[ry:ry+nh, rx:rx+nw] = mr
        inliers = len(good)
        score = min(inliers/50.0, 1.0) * 0.5  # lower confidence
        ys,xs = np.where(warped_mask>128)
        if len(xs)==0: continue
        piece_placements.append({
            'idx':p['idx'],'warped':warped,'warped_mask':warped_mask,
            'inliers':inliers,'score':score
        })
        print(f"  Piece {p['idx']}: fallback placed at ({rx},{ry}) score={score:.2f}")
        continue

    warped      = cv.warpPerspective(p['image'],H_mat,(RW,RH),borderValue=(200,200,200))
    warped_mask = cv.warpPerspective(p['mask'], H_mat,(RW,RH),borderValue=0)
    inliers = int(mask_h.sum()) if mask_h is not None else len(good)
    ys,xs = np.where(warped_mask>128)
    if len(xs)==0: continue
    score = min(inliers/30.0,1.0)*(0.7 if relaxed else 1.0)
    print(f"  Piece {p['idx']}: {inliers} inliers score={score:.2f} relaxed={relaxed}")
    piece_placements.append({
        'idx':p['idx'],'warped':warped,'warped_mask':warped_mask,
        'inliers':inliers,'score':score
    })

print(f"\nValid: {len(piece_placements)}/{len(pieces)}")

# Reconstruct — highest inliers first, no overlap
recon     = np.ones((RH,RW,3),dtype=np.uint8)*180
occupancy = np.zeros((RH,RW),dtype=np.float32)
piece_placements.sort(key=lambda x:-x['inliers'])

placed = 0
for pl in piece_placements:
    valid = pl['warped_mask']>128
    free  = valid & (occupancy<0.05)
    if free.sum()<valid.sum()*0.25:
        print(f"  Piece {pl['idx']}: skipped (conflict)")
        continue
    recon[free]     = pl['warped'][free]
    occupancy[free] = pl['score']
    placed += 1
    print(f"  Placed piece {pl['idx']}")

# Save result
tw=500
def rw(im): return cv.resize(im,(tw,int(im.shape[0]*tw/im.shape[1])))
def lbl(im,txt,good=True):
    out=im.copy()
    cv.rectangle(out,(0,0),(out.shape[1],50),(20,20,20),-1)
    cv.putText(out,txt,(10,35),cv.FONT_HERSHEY_SIMPLEX,0.75,
               (0,220,0) if good else (0,120,220),2)
    return out

p1=lbl(rw(img),   f"Scattered ({len(pieces)} pieces)")
p2=lbl(rw(recon), f"ORB+PPO ({placed}/{len(pieces)} placed)")
p3=lbl(rw(ref),   "Reference (original)")
mh=max(p1.shape[0],p2.shape[0],p3.shape[0])
def pad(im):
    return np.vstack([im,np.ones(
        (mh-im.shape[0],im.shape[1],3),dtype=np.uint8)*50])

name = os.path.splitext(os.path.basename(PIECES_PATH))[0]
out  = f'{OUT_DIR}/{name}_result.png'
cv.imwrite(out, np.hstack([pad(p1),pad(p2),pad(p3)]))
print(f"\nSaved: {out}")
print(f"Placed: {placed}/{len(pieces)}")
