import sys, os, torch, numpy as np
from PIL import Image, ImageDraw
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoders.piece_encoder import PieceEncoder
from solve_real import segment_pieces
from environment.puzzle_graph_env import GRID_SIZE, PIECE_SIZE

def solve_real_encoder(ref_path, scattered_path, encoder_dir,
                       n_pieces=10, bg_thresh=80, output="/tmp/solved.png"):
    """
    Real puzzle solver using YOUR trained encoder.
    No OpenCV. No external models. 100% your own code.
    
    Method:
      1. Segment pieces from photo
      2. Encode each piece (your piece_encoder)
      3. Encode each reference patch (same encoder)
      4. Cosine similarity → match piece to best patch
      5. Visualize reconstruction
    """
    # Load YOUR encoder
    pe = PieceEncoder(256)
    pe.load_state_dict(torch.load(
        os.path.join(encoder_dir, "piece_encoder_best.pt"),
        map_location="cpu"))
    pe.eval()

    # Step 1: Segment
    print("Step 1: Segmenting pieces...")
    pieces = segment_pieces(scattered_path, bg_thresh=bg_thresh)
    pieces = pieces[:n_pieces]
    print(f"  Using {len(pieces)} pieces")

    # Step 2: Encode pieces
    print("Step 2: Encoding pieces with YOUR encoder...")
    piece_tensors = []
    for p in pieces:
        t = torch.from_numpy(p["image"]).permute(2,0,1).float() / 255.0
        piece_tensors.append(t)
    piece_batch = torch.stack(piece_tensors)
    with torch.no_grad():
        piece_embs = pe(piece_batch)
    print(f"  Piece embeddings: {piece_embs.shape}")

    # Step 3: Encode reference patches
    print("Step 3: Encoding reference patches...")
    ref_img = np.array(Image.open(ref_path).convert("RGB"))
    H, W = ref_img.shape[:2]
    cw, ch = W // GRID_SIZE, H // GRID_SIZE

    patch_keys = []
    patch_tensors = []
    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            y1, y2 = gy*ch, min((gy+1)*ch, H)
            x1, x2 = gx*cw, min((gx+1)*cw, W)
            patch = ref_img[y1:y2, x1:x2]
            if patch.size == 0: continue
            pil = Image.fromarray(patch).resize((PIECE_SIZE, PIECE_SIZE), Image.BILINEAR)
            t = torch.from_numpy(np.array(pil)).permute(2,0,1).float() / 255.0
            patch_tensors.append(t)
            patch_keys.append((gx, gy))

    patch_batch = torch.stack(patch_tensors)
    with torch.no_grad():
        patch_embs = pe(patch_batch)
    print(f"  Patch embeddings: {patch_embs.shape}")

    # Step 4: Match pieces to patches
    print("Step 4: Matching pieces to reference patches...")
    sim = torch.mm(piece_embs, patch_embs.t())  # (N, 64)

    placements = []
    used_cells = set()
    for i in range(len(pieces)):
        scores = sim[i].numpy()
        sorted_idx = np.argsort(-scores)
        for idx in sorted_idx:
            gx, gy = patch_keys[idx]
            if (gx, gy) not in used_cells:
                used_cells.add((gx, gy))
                placements.append({
                    "piece_idx": i, "gx": gx, "gy": gy,
                    "score": float(scores[idx]),
                })
                print(f"  Piece {i+1}/{len(pieces)}: ({gx},{gy}) score={scores[idx]:.3f}")
                break

    # Step 5: Visualize
    print("Step 5: Visualizing...")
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
    draw.text((700, 0), "Encoder Reconstruction", fill=(255,255,255))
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
    p.add_argument("--output", default="/tmp/encoder_solved.png")
    args = p.parse_args()
    solve_real_encoder(args.reference, args.scattered, args.encoder_dir,
                       args.n_pieces, args.bg_threshold, args.output)
