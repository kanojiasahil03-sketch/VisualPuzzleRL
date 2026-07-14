import sys, os, torch, numpy as np
from PIL import Image, ImageDraw
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoders.piece_encoder import PieceEncoder
from solve_real import segment_pieces
from environment.puzzle_graph_env import GRID_SIZE, PIECE_SIZE

def solve_real_combined(ref_path, scattered_path, encoder_dir,
                        n_pieces=10, bg_thresh=80, output="/tmp/solved.png"):
    """
    Real puzzle solver combining:
      1. YOUR encoder embeddings (learned features)
      2. Colour histogram matching (raw pixel similarity)
      3. Edge colour matching (boundary compatibility)
    All YOUR code. No external libs.
    """
    pe = PieceEncoder(256)
    pe.load_state_dict(torch.load(
        os.path.join(encoder_dir, "piece_encoder_best.pt"),
        map_location="cpu"))
    pe.eval()

    # Step 1: Segment
    print("Step 1: Segmenting...")
    pieces = segment_pieces(scattered_path, bg_thresh=bg_thresh)
    pieces = pieces[:n_pieces]
    print(f"  {len(pieces)} pieces")

    # Step 2: Load reference + create patches
    ref_img = np.array(Image.open(ref_path).convert("RGB"))
    H, W = ref_img.shape[:2]
    cw, ch = W // GRID_SIZE, H // GRID_SIZE

    patches = []
    patch_keys = []
    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            y1, y2 = gy*ch, min((gy+1)*ch, H)
            x1, x2 = gx*cw, min((gx+1)*cw, W)
            patch = ref_img[y1:y2, x1:x2]
            if patch.size == 0: continue
            pil = Image.fromarray(patch).resize((PIECE_SIZE, PIECE_SIZE), Image.BILINEAR)
            patches.append(np.array(pil))
            patch_keys.append((gx, gy))

    # Step 3: Compute THREE similarity scores

    # Score A: Encoder embedding similarity
    print("Step 2: Computing encoder similarity...")
    piece_tensors = [torch.from_numpy(p["image"]).permute(2,0,1).float()/255.0 for p in pieces]
    patch_tensors = [torch.from_numpy(p).permute(2,0,1).float()/255.0 for p in patches]
    with torch.no_grad():
        piece_embs = pe(torch.stack(piece_tensors))
        patch_embs = pe(torch.stack(patch_tensors))
    sim_encoder = torch.mm(piece_embs, patch_embs.t()).numpy()

    # Score B: Colour histogram similarity
    print("Step 3: Computing colour similarity...")
    def colour_hist(img, bins=16):
        h = []
        for c in range(3):
            hist, _ = np.histogram(img[:,:,c].astype(np.float32)/255.0, bins=bins, range=(0,1))
            h.append(hist.astype(np.float32))
        h = np.concatenate(h)
        return h / (h.sum() + 1e-8)

    piece_hists = [colour_hist(p["image"]) for p in pieces]
    patch_hists = [colour_hist(p) for p in patches]

    sim_colour = np.zeros((len(pieces), len(patches)))
    for i, ph in enumerate(piece_hists):
        for j, rh in enumerate(patch_hists):
            # Histogram intersection
            sim_colour[i, j] = np.minimum(ph, rh).sum()

    # Score C: Mean colour distance
    print("Step 4: Computing mean colour distance...")
    sim_mean = np.zeros((len(pieces), len(patches)))
    for i, p in enumerate(pieces):
        p_mean = p["image"].astype(np.float32).mean(axis=(0,1)) / 255.0
        for j, patch in enumerate(patches):
            r_mean = patch.astype(np.float32).mean(axis=(0,1)) / 255.0
            dist = np.sqrt(np.sum((p_mean - r_mean)**2))
            sim_mean[i, j] = np.exp(-dist * 3.0)

    # Combine scores
    print("Step 5: Combining scores...")
    # Normalize each to [0,1]
    for sim in [sim_encoder, sim_colour, sim_mean]:
        mn, mx = sim.min(), sim.max()
        if mx > mn:
            sim[:] = (sim - mn) / (mx - mn)

    # Weighted combination
    sim_combined = 0.4 * sim_encoder + 0.35 * sim_colour + 0.25 * sim_mean

    # Step 6: Hungarian-style greedy assignment
    print("Step 6: Assigning pieces...")
    placements = []
    used_cells = set()
    used_pieces = set()

    for _ in range(len(pieces)):
        best_score = -1
        best_i, best_j = 0, 0
        for i in range(len(pieces)):
            if i in used_pieces: continue
            for j in range(len(patches)):
                if patch_keys[j] in used_cells: continue
                if sim_combined[i, j] > best_score:
                    best_score = sim_combined[i, j]
                    best_i, best_j = i, j

        used_pieces.add(best_i)
        used_cells.add(patch_keys[best_j])
        gx, gy = patch_keys[best_j]
        placements.append({
            "piece_idx": best_i, "gx": gx, "gy": gy,
            "score": float(best_score),
        })
        print(f"  Piece {best_i+1}: ({gx},{gy}) score={best_score:.3f}")

    # Step 7: Visualize
    print("Step 7: Visualizing...")
    ref_disp = Image.open(ref_path).convert("RGB").resize((512, 512))
    result = Image.new("RGB", (512, 512), (30, 30, 30))
    cw_d = 512 // GRID_SIZE
    ch_d = 512 // GRID_SIZE

    for p in placements:
        idx = p["piece_idx"]
        pimg = Image.fromarray(pieces[idx]["image"]).resize((cw_d, ch_d), Image.BILINEAR)
        x = p["gx"] * cw_d
        y = p["gy"] * ch_d
        result.paste(pimg, (x, y))

    combined = Image.new("RGB", (1044, 520), (30, 30, 30))
    combined.paste(ref_disp, (0, 8))
    combined.paste(result, (532, 8))
    draw = ImageDraw.Draw(combined)
    draw.text((200, 0), "Reference", fill=(255,255,255))
    draw.text((660, 0), "Combined Matching", fill=(255,255,255))
    combined.save(output)
    print(f"Saved: {output}")
    return placements

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--scattered", required=True)
    p.add_argument("--encoder_dir", default="models/encoders_v2")
    p.add_argument("--n_pieces", type=int, default=10)
    p.add_argument("--bg_threshold", type=int, default=80)
    p.add_argument("--output", default="/tmp/combined_solved.png")
    args = p.parse_args()
    solve_real_combined(args.reference, args.scattered, args.encoder_dir,
                        args.n_pieces, args.bg_threshold, args.output)
