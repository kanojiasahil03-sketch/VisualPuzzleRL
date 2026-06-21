import sys, os, numpy as np, cv2 as cv
sys.path.insert(0, '/home/sahil/puzzle_rl/src/stage2_irregular')
from irregular_generator import IrregularPuzzleGenerator
from irregular_edge_extractor import IrregularEdgeExtractor
from irregular_compatibility import build_compatibility_matrix
from graph_env import GlobalGraphEnv
from stable_baselines3 import PPO

IMG_PATH  = sys.argv[1] if len(sys.argv)>1 else 'data/test_images/IMG_0099.JPG'
N_PIECES  = int(sys.argv[2]) if len(sys.argv)>2 else 25
MODEL     = '/home/sahil/puzzle_rl/models/stage2_irregular/ppo_graph_v3'
OUT_DIR   = '/home/sahil/puzzle_rl/results/stage2_irregular'
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Image: {os.path.basename(IMG_PATH)}  Pieces: {N_PIECES}")
gen = IrregularPuzzleGenerator(IMG_PATH, n_pieces=N_PIECES, amplitude=12, seed=42, min_area_frac=0.005)
gen.generate()
piece_images = gen.extract_piece_images(use_wavy=True)
descriptors  = IrregularEdgeExtractor(gen).extract_all()
edge_adj     = gen.get_edge_adjacency(dist_thresh=10.0)
matrix, piece_ids = build_compatibility_matrix(descriptors, max_edges=10)
model = PPO.load(MODEL)
env   = GlobalGraphEnv(gen, descriptors, matrix, piece_ids, edge_adj)
obs, _ = env.reset(seed=0)
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, r, term, trunc, info = env.step(int(action))
    done = term or trunc
correct = info['correct_placed']
total   = max(info['n_pieces']-4,1)
print(f"Result: {correct}/{total} = {100*correct/total:.1f}%")

H,W = gen.H, gen.W
piece_by_idx = {p['idx']:p for p in gen.pieces}
scattered = np.ones((H,W,3),dtype=np.uint8)*240
np.random.seed(7)
for img in piece_images:
    ph,pw=img.shape[:2]
    y=np.random.randint(0,max(H-ph,1)); x=np.random.randint(0,max(W-pw,1))
    grey=np.all(np.abs(img.astype(int)-200)<10,axis=2)
    region=scattered[y:y+ph,x:x+pw]; region[~grey]=img[~grey]
    scattered[y:y+ph,x:x+pw]=region
solved=np.ones((H,W,3),dtype=np.uint8)*240
for pid in env.placed:
    p=piece_by_idx[pid]; mask=np.zeros((H,W),dtype=np.uint8)
    cv.fillPoly(mask,[p['polygon_wavy']],255); solved[mask>0]=gen.image[mask>0]
for p in gen.pieces: cv.polylines(solved,[p['polygon_wavy']],True,(255,255,255),2)
gt=gen.image.copy()
for p in gen.pieces: cv.polylines(gt,[p['polygon_wavy']],True,(255,255,255),2)
def lbl(im,txt,good=True):
    out=im.copy(); cv.rectangle(out,(0,0),(out.shape[1],50),(240,240,240),-1)
    cv.putText(out,txt,(15,35),cv.FONT_HERSHEY_SIMPLEX,0.8,(0,120,0) if good else (0,0,180),2)
    return out
tw=500
def rw(im): return cv.resize(im,(tw,int(im.shape[0]*tw/im.shape[1])))
p1=lbl(rw(scattered),f"Scattered ({len(gen.pieces)}p)")
p2=lbl(rw(solved),f"PPO ({correct}/{total}={100*correct/total:.0f}%)",correct/total>=0.7)
p3=lbl(rw(gt),"Ground Truth")
mh=max(p1.shape[0],p2.shape[0],p3.shape[0])
def pad(im): return np.vstack([im,np.ones((mh-im.shape[0],im.shape[1],3),dtype=np.uint8)*240])
name=os.path.splitext(os.path.basename(IMG_PATH))[0]
out=f'{OUT_DIR}/{name}_{N_PIECES}p_result.png'
cv.imwrite(out,np.hstack([pad(p1),pad(p2),pad(p3)]))
print(f"Saved: {out}")
