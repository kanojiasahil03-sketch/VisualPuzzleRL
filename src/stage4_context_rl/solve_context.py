import sys, os, torch, numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoders.piece_encoder import PieceEncoder
from context.set_transformer import ContextModel
from environment.puzzle_graph_env import PuzzleGraphEnv, GraphState, GRID_SIZE, N_ROT_BINS, PIECE_SIZE
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

def segment_clean(path, min_area=3000, bg_thresh=75):
    img = np.array(Image.open(path).convert("RGB"))
    H, W = img.shape[:2]
    gray = img.mean(axis=2)
    mask = gray > bg_thresh
    mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
    mask_pil = mask_pil.filter(ImageFilter.MinFilter(5))
    mask_pil = mask_pil.filter(ImageFilter.MaxFilter(3))
    mask = np.array(mask_pil) > 127
    visited = np.zeros_like(mask, dtype=bool)
    pieces = []
    def flood(y, x):
        stack = [(y, x)]; pix = []
        while stack:
            cy, cx = stack.pop()
            if cy < 0 or cy >= H or cx < 0 or cx >= W: continue
            if visited[cy, cx] or not mask[cy, cx]: continue
            visited[cy, cx] = True
            pix.append((cy, cx))
            stack.extend([(cy+1,cx),(cy-1,cx),(cy,cx+1),(cy,cx-1)])
        return pix
    for y in range(0, H, 2):
        for x in range(0, W, 2):
            if mask[y, x] and not visited[y, x]:
                pix = flood(y, x)
                if len(pix) < min_area: continue
                ys = [p[0] for p in pix]; xs = [p[1] for p in pix]
                y1, y2 = min(ys), max(ys)+1; x1, x2 = min(xs), max(xs)+1
                crop = img[y1:y2, x1:x2].copy()
                pmask = np.zeros((y2-y1, x2-x1), dtype=bool)
                for py, px in pix: pmask[py-y1, px-x1] = True
                display = crop.copy()
                display[~pmask] = [255, 255, 255]
                pil_hq = Image.fromarray(display).resize((256,256), Image.LANCZOS)
                pil_sm = Image.fromarray(display).resize((PIECE_SIZE,PIECE_SIZE), Image.LANCZOS)
                pieces.append({
                    "id": len(pieces), "image": np.array(pil_sm),
                    "image_hq": np.array(pil_hq),
                    "gx": -1, "gy": -1, "true_rot": 0,
                    "placed": False, "center": ((x1+x2)//2,(y1+y2)//2),
                    "bbox": (x1,y1,x2-x1,y2-y1), "area": len(pix),
                    "mask": np.ones((PIECE_SIZE,PIECE_SIZE), dtype=np.uint8)*255,
                })
    pieces.sort(key=lambda p: p["area"], reverse=True)
    for i, p in enumerate(pieces): p["id"] = i
    return pieces

def solve_context(ref_path, scattered_path, model_dir, encoder_dir,
                  n_pieces=4, bg_thresh=75, output="/tmp/context_solved.png"):
    # Load encoder + context model
    pe = PieceEncoder(256)
    pe.load_state_dict(torch.load(
        os.path.join(encoder_dir, "piece_encoder_best.pt"), map_location="cpu"))
    pe.eval()
    for p in pe.parameters(): p.requires_grad = False
    cm = ContextModel(pe, 256)
    cm.eval()

    # Segment
    print("Step 1: Segmenting real pieces...")
    pieces = segment_clean(scattered_path, bg_thresh=bg_thresh)
    pieces = pieces[:n_pieces]
    print(f"  {len(pieces)} pieces segmented")

    # Build context
    print("Step 2: Building puzzle context (Z_global)...")
    piece_tensors = torch.stack([
        torch.from_numpy(p["image"]).permute(2,0,1).float() / 255.0
        for p in pieces
    ]).unsqueeze(0)
    with torch.no_grad():
        Z_global, piece_ctx, piece_emb = cm(piece_tensors)
    print(f"  Z_global norm: {torch.norm(Z_global).item():.4f}")
    print(f"  Active context dims: {(Z_global.abs() > 0.01).sum().item()}/256")

    # Load PPO
    print("Step 3: Loading PPO agent...")
    def make_env():
        e = PuzzleGraphEnv(os.path.dirname(ref_path), cm, n_pieces=n_pieces)
        return ActionMasker(e, lambda ev: ev.get_action_masks())
    vecnorm = os.path.join(model_dir, f"vecnorm_{n_pieces}p.pkl")
    if not os.path.exists(vecnorm):
        vecnorm = os.path.join(model_dir, "vecnorm_4p.pkl")
    model_file = os.path.join(model_dir, f"ppo_{n_pieces}p_final.zip")
    if not os.path.exists(model_file):
        model_file = os.path.join(model_dir, "ppo_4p_final.zip")
    ppo_vec = DummyVecEnv([make_env])
    ppo_vec = VecNormalize.load(vecnorm, ppo_vec)
    ppo_vec.training = False
    ppo_model = MaskablePPO.load(model_file, env=ppo_vec)

    # Setup env with real pieces
    print("Step 4: PPO solving with context...")
    env = PuzzleGraphEnv(os.path.dirname(ref_path), cm, n_pieces=n_pieces)
    obs, _ = env.reset()
    env.pieces = pieces[:n_pieces]
    env.reference = np.array(Image.open(ref_path).convert("RGB").resize(
        (256,256), Image.LANCZOS))
    env.graph = GraphState(n_pieces, GRID_SIZE)
    env.placed_ids = set()
    env.steps = 0
    env._extract_context()
    obs = env._build_obs(0)

    placements = []
    masks = env.get_action_masks()
    for step in range(n_pieces):
        obs_norm = ppo_vec.normalize_obs(obs[None])[0]
        act, _ = ppo_model.predict(obs_norm, deterministic=True, action_masks=masks)
        pi = int(act[0]); pa = int(act[1])
        rb = pa % N_ROT_BINS; ci = pa // N_ROT_BINS
        gx = ci % GRID_SIZE; gy = ci // GRID_SIZE
        angle = rb * (360 // N_ROT_BINS)
        placements.append({"step":step, "piece_idx":pi, "gx":gx, "gy":gy, "rot":angle})
        print(f"  Step {step+1}: piece {pi+1} -> ({gx},{gy}) rot={angle}")
        obs, _, term, trunc, _ = env.step(act)
        masks = env.get_action_masks()
        if term or trunc: break

    # Visualize with HQ images
    print("Step 5: Visualizing...")
    ref_disp = Image.open(ref_path).convert("RGB").resize((512, 512))
    result = Image.new("RGB", (512, 512), (30, 30, 30))
    cw_d, ch_d = 512 // GRID_SIZE, 512 // GRID_SIZE

    for p in placements:
        idx = p["piece_idx"]
        pimg = Image.fromarray(pieces[idx]["image_hq"]).resize((cw_d, ch_d), Image.LANCZOS)
        if p["rot"] > 0:
            pimg = pimg.rotate(-p["rot"], resample=Image.BILINEAR, expand=False)
        result.paste(pimg, (p["gx"]*cw_d, p["gy"]*ch_d))

    combined = Image.new("RGB", (1044, 520), (30, 30, 30))
    combined.paste(ref_disp, (0, 8))
    combined.paste(result, (532, 8))
    draw = ImageDraw.Draw(combined)
    draw.text((180, 0), "Reference", fill=(255,255,255))
    draw.text((640, 0), "Context-Aware PPO Solution", fill=(255,255,255))
    combined.save(output)
    print(f"Saved: {output}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--scattered", required=True)
    p.add_argument("--model_dir", default="models/ppo_encoderv2/stage_0_4p")
    p.add_argument("--encoder_dir", default="models/encoders_v2")
    p.add_argument("--n_pieces", type=int, default=4)
    p.add_argument("--bg_threshold", type=int, default=75)
    p.add_argument("--output", default="/tmp/context_solved.png")
    args = p.parse_args()
    solve_context(args.reference, args.scattered, args.model_dir,
                  args.encoder_dir, args.n_pieces, args.bg_threshold, args.output)
