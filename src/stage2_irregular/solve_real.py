"""
solve_real.py - Solve a puzzle from a REAL photo of cut pieces.
Usage: python3 solve_real.py <photo_of_scattered_pieces>
Example: python3 solve_real.py data/test_images/real_image.jpeg
"""
import sys, os
import numpy as np
import cv2 as cv

OUT_DIR = '/home/sahil/puzzle_rl/results/stage2_irregular/real_solve'
os.makedirs(OUT_DIR, exist_ok=True)

IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else \
           '/home/sahil/puzzle_rl/data/test_images/real_image.jpeg'

print(f"\n{'='*55}")
print(f"Real piece solver")
print(f"Image: {os.path.basename(IMG_PATH)}")
print(f"{'='*55}")

# ── Step 1: Load + resize ─────────────────────────────────
img = cv.imread(IMG_PATH)
if img is None:
    print(f"ERROR: Cannot load {IMG_PATH}")
    sys.exit(1)
H, W = img.shape[:2]
scale = min(1200/W, 1600/H, 1.0)
if scale < 1.0:
    img = cv.resize(img, (int(W*scale), int(H*scale)))
    H, W = img.shape[:2]
print(f"Image loaded: {W}x{H}")

# ── Step 2: Detect pieces (white paper on wood background) ──
hsv  = cv.cvtColor(img, cv.COLOR_BGR2HSV)
mask = cv.inRange(hsv, (0, 0, 160), (180, 50, 255))

kernel = cv.getStructuringElement(cv.MORPH_RECT, (5,5))
mask   = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=4)
mask   = cv.morphologyEx(mask, cv.MORPH_OPEN,  kernel, iterations=2)

contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

pieces = []
for cnt in contours:
    area = cv.contourArea(cnt)
    if area < 0.003*H*W or area > 0.40*H*W:
        continue
    x, y, w, h = cv.boundingRect(cnt)
    if max(w,h) / max(min(w,h),1) > 8:
        continue

    hull = cv.convexHull(cnt)
    piece_mask = np.zeros((H,W), dtype=np.uint8)
    cv.fillPoly(piece_mask, [hull], 255)
    piece_img = img.copy()
    piece_img[piece_mask == 0] = [200,200,200]
    x,y,w,h = cv.boundingRect(hull)
    crop = piece_img[y:y+h, x:x+w]

    pieces.append({
        'idx':     len(pieces),
        'image':   crop,
        'contour': hull,
        'bbox':    (x,y,w,h),
        'area':    area,
        'center':  np.array([x+w//2, y+h//2]),
    })

print(f"Detected {len(pieces)} pieces")
if len(pieces) < 3:
    print("ERROR: Too few pieces. Check image.")
    sys.exit(1)

# ── Step 3: Save debug + pieces grid ─────────────────────
debug = img.copy()
for p in pieces:
    cv.drawContours(debug, [p['contour']], -1, (0,255,0), 2)
    x,y,w,h = p['bbox']
    cv.putText(debug, str(p['idx']), (x+5,y+25),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
cv.imwrite(f'{OUT_DIR}/debug_detection.png', debug)

cols = min(5, len(pieces))
rows = (len(pieces)+cols-1)//cols
cw, ch = 250, 200
grid = np.ones((rows*ch, cols*cw, 3), dtype=np.uint8)*240
for i, p in enumerate(pieces):
    r, c = i//cols, i%cols
    h2,w2 = p['image'].shape[:2]
    sc = min((cw-10)/w2, (ch-30)/h2)
    rw2,rh2 = max(int(w2*sc),1), max(int(h2*sc),1)
    resized = cv.resize(p['image'], (rw2,rh2))
    yo = r*ch+25
    xo = c*cw+(cw-rw2)//2
    grid[yo:yo+rh2, xo:xo+rw2] = resized
    cv.putText(grid, f'P{i}', (c*cw+5,r*ch+18),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (50,50,50), 1)
cv.imwrite(f'{OUT_DIR}/detected_pieces.png', grid)
print(f"Saved: debug_detection.png + detected_pieces.png")

# ── Step 4: Edge features ─────────────────────────────────
print("\nExtracting edge features...")

def piece_edges(contour):
    eps   = 0.02 * cv.arcLength(contour, True)
    approx = cv.approxPolyDP(contour, eps, True)
    pts   = approx.reshape(-1,2).astype(float)
    n     = len(pts)
    edges = []
    for e in range(n):
        p1,p2 = pts[e], pts[(e+1)%n]
        edges.append({
            'edge_idx': e,
            'p1': p1, 'p2': p2,
            'midpoint': (p1+p2)/2,
            'length': np.linalg.norm(p2-p1),
        })
    return edges

def edge_colour(p1, p2, n=15):
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    t   = np.linspace(0,1,n)
    samples = []
    for ti in t:
        pt = p1+ti*(p2-p1)
        x,y = int(pt[0]), int(pt[1])
        if 0<=x<W and 0<=y<H:
            samples.append(lab[y,x].astype(float))
    return np.mean(samples,axis=0) if samples else np.zeros(3)

all_edges = {}
for p in pieces:
    edges = piece_edges(p['contour'])
    for e in edges:
        e['colour'] = edge_colour(e['p1'], e['p2'])
    all_edges[p['idx']] = edges
    print(f"  Piece {p['idx']}: {len(edges)} edges")

# ── Step 5: Compatibility + greedy assembly ───────────────
print("\nAssembling...")

def compat(ea, eb):
    la,lb = ea['length'], eb['length']
    length_s = min(la,lb)/max(max(la,lb),1)
    colour_s = 1/(1+np.linalg.norm(ea['colour']-eb['colour'])/30)
    dist_s   = 1/(1+np.linalg.norm(ea['midpoint']-eb['midpoint'])/(W*0.1))
    return 0.3*length_s + 0.3*colour_s + 0.4*dist_s

n = len(pieces)
pair_scores = {}
for i in range(n):
    for j in range(i+1,n):
        best = max((compat(ea,eb)
                    for ea in all_edges[i]
                    for eb in all_edges[j]), default=0)
        pair_scores[(i,j)] = best

# Greedy: always commit highest-scoring unresolved pair
sorted_pairs = sorted(pair_scores.items(), key=lambda x:-x[1])
placed, assembly = {0}, []
for (i,j), score in sorted_pairs:
    if i in placed and j not in placed:
        placed.add(j); assembly.append((i,j,score))
    elif j in placed and i not in placed:
        placed.add(i); assembly.append((j,i,score))
    if len(placed) >= n:
        break

correct = len(assembly)
total   = n-1
pct     = 100*correct/max(total,1)
print(f"Assembled: {correct}/{total} = {pct:.1f}%")

# ── Step 6: Visualise ────────────────────────────────────
vis = img.copy()
for pi,pj,score in assembly:
    ci = tuple(pieces[pi]['center'].astype(int))
    cj = tuple(pieces[pj]['center'].astype(int))
    cv.line(vis, ci, cj, (0,int(255*score),0), 2)
for p in pieces:
    cv.drawContours(vis,[p['contour']],-1,(255,255,255),2)
    cv.circle(vis,tuple(p['center'].astype(int)),6,(0,255,0),-1)

tw = 500
def rw(im):
    return cv.resize(im,(tw,int(im.shape[0]*tw/im.shape[1])))
def lbl(im,txt,good=True):
    out=im.copy()
    cv.rectangle(out,(0,0),(out.shape[1],45),(240,240,240),-1)
    cv.putText(out,txt,(10,32),cv.FONT_HERSHEY_SIMPLEX,0.7,
               (0,120,0) if good else (0,0,180),2)
    return out

p1 = lbl(rw(img),  f"Real photo ({n} pieces)")
p2 = lbl(rw(vis),  f"Assembly ({correct}/{total}={pct:.0f}%)", pct>=60)
p3 = lbl(rw(grid), f"Detected pieces")

mh = max(p1.shape[0],p2.shape[0],p3.shape[0])
def pad(im):
    return np.vstack([im,np.ones((mh-im.shape[0],im.shape[1],3),dtype=np.uint8)*240])

name = os.path.splitext(os.path.basename(IMG_PATH))[0]
out  = f'{OUT_DIR}/{name}_result.png'
cv.imwrite(out, np.hstack([pad(p1),pad(p2),pad(p3)]))
print(f"\nSaved: {out}")
print(f"{'='*55}")
