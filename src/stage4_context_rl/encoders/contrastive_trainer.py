"""
encoders/contrastive_trainer.py

Contrastive alignment training between piece encoder and reference encoder.

What this trains:
  The piece encoder learns to map piece images into the same
  latent space as the reference encoder defines.

  After training:
    similar pieces (from same region) → close embeddings
    different pieces (from different regions) → far embeddings
    piece embedding ≈ corresponding reference patch embedding

Loss functions:
  1. NT-Xent (InfoNCE): global contrastive loss
     piece embedding vs reference global embedding
     positives: piece from same image
     negatives: pieces from different images in batch

  2. Local alignment loss:
     each piece embedding vs its corresponding reference patch
     MSE in embedding space

  3. Edge compatibility loss:
     binary: do these two pieces share an edge? yes/no
     trains encoder to capture edge geometry

Reference encoder is FROZEN after this training.
Piece encoder weights are used by RL agent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os, sys, glob, random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from encoders.piece_encoder import PieceEncoder
from encoders.reference_encoder import ReferenceEncoder

PIECE_SIZE = 64
REF_SIZE   = 256


def load_image(path, size):
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0


def to_tensor(img_np):
    """(H,W,3) float32 → (1,3,H,W) tensor"""
    return torch.from_numpy(img_np).permute(2,0,1).unsqueeze(0)


class PuzzleContrastiveDataset(torch.utils.data.Dataset):
    """
    Dataset for contrastive encoder training.

    Each sample:
      reference image (256x256)
      N piece crops from that image (64x64 each)
      piece positions (which grid cell each piece came from)
      edge pairs (which pieces share edges)
    """

    def __init__(self, image_dir, n_pieces=9, augment=True):
        exts = ["*.jpg","*.jpeg","*.png","*.JPG","*.JPEG","*.PNG"]
        self.paths = []
        for ext in exts:
            self.paths += glob.glob(os.path.join(image_dir, ext))
        assert len(self.paths) > 0, f"No images in {image_dir}"
        self.n_pieces = n_pieces
        self.augment  = augment
        print(f"[Dataset] {len(self.paths)} images | n_pieces={n_pieces}")

    def __len__(self):
        return len(self.paths) * 4  # augment by returning same image 4x

    def __getitem__(self, idx):
        path = self.paths[idx % len(self.paths)]

        # Load reference
        ref = load_image(path, REF_SIZE)

        # Cut into grid pieces
        H, W = REF_SIZE, REF_SIZE
        cols = int(np.ceil(np.sqrt(self.n_pieces)))
        rows = int(np.ceil(self.n_pieces / cols))
        cw, ch = W // cols, H // rows

        pieces = []
        positions = []  # (gx, gy) for each piece

        for r in range(rows):
            for c in range(cols):
                if len(pieces) >= self.n_pieces:
                    break
                y1, y2 = r*ch, min((r+1)*ch, H)
                x1, x2 = c*cw, min((c+1)*cw, W)
                crop = ref[y1:y2, x1:x2]

                # Resize to PIECE_SIZE
                pil = Image.fromarray((crop*255).astype(np.uint8))
                pil = pil.resize((PIECE_SIZE, PIECE_SIZE), Image.BILINEAR)
                piece = np.array(pil, dtype=np.float32) / 255.0

                # Random rotation augmentation
                if self.augment:
                    angle = random.choice([0, 90, 180, 270])
                    pil_r = Image.fromarray((piece*255).astype(np.uint8))
                    pil_r = pil_r.rotate(angle)
                    piece = np.array(pil_r, dtype=np.float32) / 255.0

                pieces.append(piece)
                positions.append((c, r))  # (gx, gy)

        # Build edge pairs (adjacent pieces share an edge)
        edge_pairs = []
        edge_labels = []
        n = len(pieces)
        for i in range(n):
            for j in range(i+1, n):
                gxi, gyi = positions[i]
                gxj, gyj = positions[j]
                # Adjacent if differ by 1 in exactly one direction
                is_adjacent = (
                    (abs(gxi-gxj)==1 and gyi==gyj) or
                    (gxi==gxj and abs(gyi-gyj)==1)
                )
                edge_pairs.append((i, j))
                edge_labels.append(1 if is_adjacent else 0)

        # Convert to tensors
        ref_t    = torch.from_numpy(ref).permute(2,0,1).float()
        pieces_t = torch.stack([
            torch.from_numpy(p).permute(2,0,1).float()
            for p in pieces
        ])  # (N, 3, 64, 64)

        return {
            "reference":   ref_t,          # (3, 256, 256)
            "pieces":      pieces_t,        # (N, 3, 64, 64)
            "positions":   positions,       # list of (gx, gy)
            "edge_pairs":  edge_pairs,      # list of (i, j)
            "edge_labels": edge_labels,     # list of 0/1
        }


def nt_xent_loss(emb_a, emb_b, temperature=0.07):
    """
    NT-Xent contrastive loss.
    emb_a, emb_b: (B, D) L2-normalised embeddings
    Positives: (emb_a[i], emb_b[i]) for same i
    Negatives: all other cross-pairs in batch
    """
    B = emb_a.shape[0]
    emb = torch.cat([emb_a, emb_b], dim=0)  # (2B, D)
    sim = torch.mm(emb, emb.t()) / temperature  # (2B, 2B)

    # Mask out self-similarity
    mask = torch.eye(2*B, device=emb.device).bool()
    sim.masked_fill_(mask, float('-inf'))

    # Labels: for i in [0,B), positive is i+B; for i in [B,2B), positive is i-B
    labels = torch.cat([
        torch.arange(B, 2*B),
        torch.arange(0, B)
    ]).to(emb.device)

    loss = F.cross_entropy(sim, labels)
    return loss


def local_alignment_loss(piece_embs, ref_encoder, ref_images, positions, grid_size=4):
    """
    Each piece embedding should be close to its corresponding
    reference patch embedding.
    """
    total_loss = torch.tensor(0.0, device=piece_embs[0].device)
    count = 0

    for b_idx, (ref_img, pos_list, p_embs) in enumerate(
        zip(ref_images, positions, piece_embs)
    ):
        ref_batch = ref_img.unsqueeze(0)
        for i, ((gx, gy), p_emb) in enumerate(zip(pos_list, p_embs)):
            patch_emb = ref_encoder.get_patch_embedding(
                ref_batch, gx % grid_size, gy % grid_size, grid_size
            )
            total_loss += F.mse_loss(p_emb.unsqueeze(0), patch_emb)
            count += 1

    return total_loss / max(count, 1)


class EdgePredictor(nn.Module):
    """
    Binary classifier: do two pieces share an edge?
    Input: concatenation of two piece embeddings (512-dim)
    Output: probability (scalar)

    Trains piece encoder to capture edge geometry implicitly.
    """
    def __init__(self, embed_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, emb_a, emb_b):
        x = torch.cat([emb_a, emb_b], dim=-1)
        return self.net(x).squeeze(-1)


def train_encoders(
    image_dir,
    out_dir,
    n_pieces=9,
    epochs=50,
    batch_size=4,
    lr=1e-3,
    device="cpu",
):
    """
    Main training function for piece encoder + edge predictor.

    After this runs:
      out_dir/piece_encoder.pt  ← used by RL agent
      out_dir/ref_encoder.pt    ← used for context model init
      out_dir/edge_predictor.pt ← used in graph environment
    """
    os.makedirs(out_dir, exist_ok=True)

    # Models
    piece_enc  = PieceEncoder(embed_dim=256).to(device)
    ref_enc    = ReferenceEncoder(embed_dim=256).to(device)
    edge_pred  = EdgePredictor(embed_dim=256).to(device)

    # Dataset
    dataset = PuzzleContrastiveDataset(image_dir, n_pieces=n_pieces)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size,
        shuffle=True, collate_fn=lambda x: x
    )

    # Optimiser — trains piece encoder + edge predictor
    # Reference encoder is updated too (defines target space)
    optim = torch.optim.Adam(
        list(piece_enc.parameters()) +
        list(ref_enc.parameters()) +
        list(edge_pred.parameters()),
        lr=lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)

    print(f"\nTraining encoders:")
    print(f"  Images:     {len(dataset.paths)}")
    print(f"  N pieces:   {n_pieces}")
    print(f"  Epochs:     {epochs}")
    print(f"  Device:     {device}")
    print(f"  Output:     {out_dir}\n")

    best_loss = float("inf")

    for epoch in range(epochs):
        epoch_losses = {"total":0, "contrastive":0, "local":0, "edge":0}
        n_batches = 0

        for batch in loader:
            optim.zero_grad()
            batch_loss = torch.tensor(0.0)

            # Collect global embeddings for NT-Xent
            piece_global_embs = []
            ref_global_embs   = []

            for sample in batch:
                ref_img   = sample["reference"].to(device)     # (3,256,256)
                pieces    = sample["pieces"].to(device)         # (N,3,64,64)
                positions = sample["positions"]
                pairs     = sample["edge_pairs"]
                labels    = sample["edge_labels"]

                # Encode reference
                ref_emb, _ = ref_enc(ref_img.unsqueeze(0))   # (1,256)
                ref_global_embs.append(ref_emb.squeeze(0))

                # Encode all pieces
                p_embs = piece_enc(pieces)  # (N, 256)

                # Global piece embedding = mean of all pieces
                piece_global_embs.append(p_embs.mean(0))

                # Local alignment loss
                local_loss = torch.tensor(0.0)
                for i, (gx, gy) in enumerate(positions):
                    patch_emb = ref_enc.get_patch_embedding(
                        ref_img.unsqueeze(0), gx % 4, gy % 4, 4
                    )
                    # patch_emb is 128-dim, p_embs is 256-dim
                    # Use cosine similarity instead of MSE to avoid dim mismatch
                    p_norm = F.normalize(p_embs[i].unsqueeze(0), dim=-1)
                    r_norm = F.normalize(patch_emb[:, :256] if patch_emb.shape[-1] >= 256
                                        else F.pad(patch_emb, (0, 256-patch_emb.shape[-1])), dim=-1)
                    local_loss += (1.0 - (p_norm * r_norm).sum(dim=-1)).mean()
                local_loss /= max(len(positions), 1)

                # Edge compatibility loss
                if len(pairs) > 0:
                    pair_idx = random.sample(
                        range(len(pairs)),
                        min(16, len(pairs))
                    )
                    edge_loss = torch.tensor(0.0)
                    for k in pair_idx:
                        i, j   = pairs[k]
                        label  = torch.tensor(
                            [float(labels[k])], device=device
                        )
                        pred   = torch.sigmoid(
                            edge_pred(
                                p_embs[i].unsqueeze(0),
                                p_embs[j].unsqueeze(0)
                            )
                        )
                        edge_loss += F.binary_cross_entropy(pred, label)
                    edge_loss /= len(pair_idx)
                else:
                    edge_loss = torch.tensor(0.0)

                batch_loss = batch_loss + 0.3*local_loss + 0.4*edge_loss
                epoch_losses["local"] += local_loss.item()
                epoch_losses["edge"]  += edge_loss.item()

            # NT-Xent contrastive loss across batch
            if len(piece_global_embs) >= 2:
                p_emb_stack = torch.stack(piece_global_embs)
                r_emb_stack = torch.stack(ref_global_embs)
                contrastive = nt_xent_loss(p_emb_stack, r_emb_stack)
                batch_loss  = batch_loss + 0.3 * contrastive
                epoch_losses["contrastive"] += contrastive.item()

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(piece_enc.parameters(), 1.0)
            optim.step()

            epoch_losses["total"] += batch_loss.item()
            n_batches += 1

        scheduler.step()

        avg = {k: v/max(n_batches,1) for k,v in epoch_losses.items()}

        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"total={avg['total']:.4f} | "
                  f"contrast={avg['contrastive']:.4f} | "
                  f"local={avg['local']:.4f} | "
                  f"edge={avg['edge']:.4f}")

        if avg["total"] < best_loss:
            best_loss = avg["total"]
            torch.save(piece_enc.state_dict(),
                       os.path.join(out_dir, "piece_encoder_best.pt"))
            torch.save(ref_enc.state_dict(),
                       os.path.join(out_dir, "ref_encoder_best.pt"))
            torch.save(edge_pred.state_dict(),
                       os.path.join(out_dir, "edge_predictor_best.pt"))

    # Save final
    torch.save(piece_enc.state_dict(),
               os.path.join(out_dir, "piece_encoder_final.pt"))
    torch.save(ref_enc.state_dict(),
               os.path.join(out_dir, "ref_encoder_final.pt"))
    torch.save(edge_pred.state_dict(),
               os.path.join(out_dir, "edge_predictor_final.pt"))

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Saved to: {out_dir}")
    return piece_enc, ref_enc, edge_pred


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", required=True)
    p.add_argument("--out_dir",
                   default="/home/sahil/puzzle_rl/src/stage4_context_rl/models/encoders")
    p.add_argument("--n_pieces", type=int, default=9)
    p.add_argument("--epochs",   type=int, default=50)
    p.add_argument("--batch",    type=int, default=4)
    p.add_argument("--lr",       type=float, default=1e-3)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_encoders(
        args.image_dir, args.out_dir,
        args.n_pieces, args.epochs,
        args.batch, args.lr, device
    )
