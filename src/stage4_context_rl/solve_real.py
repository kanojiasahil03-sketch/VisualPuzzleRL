import sys, os, torch, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoders.piece_encoder import PieceEncoder
from context.set_transformer import ContextModel
from environment.puzzle_graph_env import GRID_SIZE, N_ROT_BINS, PIECE_SIZE

def segment_pieces(path, min_area=2000, bg_thresh=80):
    img = np.array(Image.open(path).convert("RGB"))
    H, W = img.shape[:2]
    gray = img.mean(axis=2)
    mask = gray > bg_thresh
    visited = np.zeros_like(mask, dtype=bool)
    pieces = []
    def flood(y, x):
        stack = [(y,x)]; pix = []
        while stack:
            cy,cx = stack.pop()
            if cy<0 or cy>=H or cx<0 or cx>=W: continue
            if visited[cy,cx] or not mask[cy,cx]: continue
            visited[cy,cx] = True
            pix.append((cy,cx))
            stack.extend([(cy+1,cx),(cy-1,cx),(cy,cx+1),(cy,cx-1)])
        return pix
    for y in range(H):
        for x in range(W):
            if mask[y,x] and not visited[y,x]:
                pix = flood(y,x)
                if len(pix) < min_area: continue
                ys = [p[0] for p in pix]; xs = [p[1] for p in pix]
                y1,y2 = min(ys),max(ys)+1; x1,x2 = min(xs),max(xs)+1
                crop = img[y1:y2,x1:x2].copy()
                pmask = np.zeros((y2-y1,x2-x1),dtype=bool)
                for py,px in pix: pmask[py-y1,px-x1] = True
                crop[~pmask] = 200
                pil = Image.fromarray(crop).resize((PIECE_SIZE,PIECE_SIZE),Image.BILINEAR)
                pieces.append({"image":np.array(pil),"bbox":(x1,y1,x2-x1,y2-y1),
                               "center":((x1+x2)//2,(y1+y2)//2),"area":len(pix)})
    pieces.sort(key=lambda p:p["area"],reverse=True)
    print(f"Segmented {len(pieces)} pieces")
    return pieces

def solve(ref_path, pieces, model_dir, encoder_dir, n_pieces=4):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from environment.puzzle_graph_env import PuzzleGraphEnv
    pe = PieceEncoder(256)
    pe.load_state_dict(torch.load(os.path.join(encoder_dir,"piece_encoder_best.pt"),map_location="cpu"))
    pe.eval()
    for p in pe.parameters(): p.requires_grad = False
    cm = ContextModel(pe,256); cm.eval()
    ref_dir = os.path.dirname(ref_path)
    if not ref_dir: ref_dir = "."
    def make_env():
        e = PuzzleGraphEnv(ref_dir, cm, n_pieces=n_pieces)
        return ActionMasker(e, lambda ev: ev.get_action_masks())
    vecnorm = os.path.join(model_dir, f"vecnorm_{n_pieces}p.pkl")
    if not os.path.exists(vecnorm): vecnorm = os.path.join(model_dir,"vecnorm_4p.pkl")
    model_file = os.path.join(model_dir, f"ppo_{n_pieces}p_final.zip")
    if not os.path.exists(model_file): model_file = os.path.join(model_dir,"ppo_4p_final.zip")
    ppo_vec = DummyVecEnv([make_env])
    ppo_vec = VecNormalize.load(vecnorm, ppo_vec)
    ppo_vec.training = False
    ppo_model = MaskablePPO.load(model_file, env=ppo_vec)
    env = PuzzleGraphEnv(ref_dir, cm, n_pieces=n_pieces)
    obs, _ = env.reset()
    env.pieces = [{"id":i,"image":p["image"],"gx":-1,"gy":-1,"true_rot":0,
                   "placed":False,"center":p["center"],"bbox":p["bbox"],
                   "mask":np.ones((PIECE_SIZE,PIECE_SIZE),dtype=np.uint8)*255}
                  for i,p in enumerate(pieces[:n_pieces])]
    env.reference = np.array(Image.open(ref_path).convert("RGB").resize((256,256),Image.BILINEAR))
    env._extract_context()
    obs = env._build_obs(0)
    placements = []
    masks = env.get_action_masks()
    for step in range(n_pieces):
        obs_norm = ppo_vec.normalize_obs(obs[None])[0]
        act,_ = ppo_model.predict(obs_norm, deterministic=True, action_masks=masks)
        pi = int(act[0]); pa = int(act[1])
        rb = pa % N_ROT_BINS; ci = pa // N_ROT_BINS
        gx = ci % GRID_SIZE; gy = ci // GRID_SIZE
        angle = rb * (360 // N_ROT_BINS)
        placements.append({"step":step,"piece_idx":pi,"gx":gx,"gy":gy,"rot":angle})
        print(f"  Step {step+1}: piece {pi} -> ({gx},{gy}) rot={angle}")
        obs, _, term, trunc, _ = env.step(act)
        masks = env.get_action_masks()
        if term or trunc: break
    return placements

def visualize(ref_path, pieces, placements, output):
    ref = Image.open(ref_path).convert("RGB").resize((512,512))
    result = Image.new("RGB", (512,512), (200,200,200))
    draw = ImageDraw.Draw(result)
    cw = 512 // GRID_SIZE; ch = 512 // GRID_SIZE
    for i in range(GRID_SIZE+1):
        draw.line([(i*cw,0),(i*cw,512)], fill=(150,150,150), width=1)
        draw.line([(0,i*ch),(512,i*ch)], fill=(150,150,150), width=1)
    for p in placements:
        idx = p["piece_idx"]
        if idx >= len(pieces): continue
        pimg = Image.fromarray(pieces[idx]["image"]).resize((cw,ch),Image.BILINEAR)
        if p["rot"] > 0: pimg = pimg.rotate(p["rot"])
        x = p["gx"]*cw; y = p["gy"]*ch
        result.paste(pimg, (x,y))
    # Save side by side: reference | result
    combined = Image.new("RGB", (1024+20, 512), (50,50,50))
    combined.paste(ref, (0,0))
    combined.paste(result, (532,0))
    draw2 = ImageDraw.Draw(combined)
    draw2.text((10,5), "Reference", fill=(255,255,255))
    draw2.text((542,5), "PPO Reconstruction", fill=(255,255,255))
    combined.save(output)
    print(f"Saved: {output}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--scattered", required=True)
    p.add_argument("--model_dir", default="models/ppo_exp5_rotreward/stage_0_4p")
    p.add_argument("--encoder_dir", default="models/encoders")
    p.add_argument("--n_pieces", type=int, default=4)
    p.add_argument("--output", default="/tmp/puzzle_solution.png")
    p.add_argument("--bg_threshold", type=int, default=60)
    args = p.parse_args()
    print("Step 1: Segmenting pieces...")
    pieces = segment_pieces(args.scattered, bg_thresh=args.bg_threshold)
    if len(pieces) < args.n_pieces:
        print(f"Found {len(pieces)} pieces, need {args.n_pieces}. Try lower --bg_threshold")
    print(f"Step 2: Solving with PPO...")
    placements = solve(args.reference, pieces, args.model_dir, args.encoder_dir, args.n_pieces)
    print(f"Step 3: Visualizing...")
    visualize(args.reference, pieces, placements, args.output)
    print("Done!")
