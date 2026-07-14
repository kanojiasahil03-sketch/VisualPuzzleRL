"""
encoders/fast_trainer.py
Contrastive encoder training using pre-generated puzzle cuts.
Loads from data/precut/*.npz — no cutting during training.
Fast: ~10 mins on CPU.
"""

import os, sys, glob, random, numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from encoders.piece_encoder import PieceEncoder
from encoders.reference_encoder import ReferenceEncoder

PIECE_SIZE = 64
EMBED_DIM  = 256


def rotate_np(img, angle):
    return np.array(Image.fromarray(img).rotate(float(angle), resample=Image.BILINEAR))


class PreCutDataset(torch.utils.data.Dataset):
    def __init__(self, precut_dir, augment=True):
        self.files   = sorted(glob.glob(os.path.join(precut_dir, "*.npz")))
        self.augment = augment
        assert len(self.files) > 0, f"No .npz files in {precut_dir}"
        print(f"[Dataset] {len(self.files)} precut puzzles")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d       = np.load(self.files[idx])
        ref_img = d["ref_img"]      # (256,256,3)
        pieces  = d["pieces"]       # (N,64,64,3)

        # Realistic augmentation per piece
        aug_pieces = []
        for p in pieces:
            if self.augment:
                # Random rotation
                angle = random.choice([0,45,90,135,180,225,270,315])
                p = rotate_np(p, angle)
                # Random brightness (simulate lighting)
                brightness = random.uniform(0.7, 1.3)
                p = np.clip(p.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
                # Random noise (simulate camera)
                if random.random() > 0.5:
                    noise = np.random.normal(0, 10, p.shape).astype(np.float32)
                    p = np.clip(p.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                # Random colour jitter
                if random.random() > 0.5:
                    for ch in range(3):
                        shift = random.randint(-15, 15)
                        p[:,:,ch] = np.clip(p[:,:,ch].astype(np.int16) + shift, 0, 255).astype(np.uint8)
                # Random grey border (simulate shadows)
                if random.random() > 0.5:
                    bw = random.randint(2, 6)
                    p[:bw,:] = 180; p[-bw:,:] = 180
                    p[:,:bw] = 180; p[:,-bw:] = 180
            aug_pieces.append(p)

        ref_t    = torch.from_numpy(ref_img).permute(2,0,1).float() / 255.0
        pieces_t = torch.stack([
            torch.from_numpy(p).permute(2,0,1).float() / 255.0
            for p in aug_pieces
        ])
        return ref_t, pieces_t


def nt_xent_loss(a, b, temperature=0.07):
    B   = a.shape[0]
    emb = torch.cat([a, b], dim=0)
    sim = torch.mm(emb, emb.t()) / temperature
    sim.fill_diagonal_(float("-inf"))
    labels = torch.cat([torch.arange(B,2*B), torch.arange(0,B)]).to(a.device)
    return F.cross_entropy(sim, labels)


class EdgePredictor(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim*2, 256), nn.ReLU(),
            nn.Linear(256, 64),   nn.ReLU(),
            nn.Linear(64, 1),
        )
    def forward(self, a, b):
        return self.net(torch.cat([a,b], dim=-1)).squeeze(-1)


def train(precut_dir, out_dir, epochs=30, batch_size=8, lr=1e-3, device="cpu"):
    os.makedirs(out_dir, exist_ok=True)

    dataset = PreCutDataset(precut_dir)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )

    piece_enc = PieceEncoder(EMBED_DIM).to(device)
    ref_enc   = ReferenceEncoder(EMBED_DIM).to(device)
    edge_pred = EdgePredictor(EMBED_DIM).to(device)

    optim = torch.optim.Adam(
        list(piece_enc.parameters()) +
        list(ref_enc.parameters()) +
        list(edge_pred.parameters()),
        lr=lr
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)

    print(f"Training: {epochs} epochs | batch={batch_size} | device={device}")
    best_loss = float("inf")

    for epoch in range(epochs):
        total_loss = 0.0
        n_batches  = 0

        for ref_imgs, pieces_batch in loader:
            ref_imgs     = ref_imgs.to(device)      # (B,3,256,256)
            pieces_batch = pieces_batch.to(device)  # (B,N,3,64,64)
            B, N, C, H, W = pieces_batch.shape

            optim.zero_grad()

            # Encode reference
            ref_emb, ref_spatial = ref_enc(ref_imgs)  # (B,256)

            # Encode all pieces (flatten B*N)
            pieces_flat = pieces_batch.reshape(B*N, C, H, W)
            p_embs_flat = piece_enc(pieces_flat)       # (B*N,256)
            p_embs      = p_embs_flat.reshape(B, N, EMBED_DIM)

            # Mean piece embedding per puzzle
            piece_mean = p_embs.mean(dim=1)            # (B,256)

            # Loss 1: NT-Xent between piece mean and reference
            loss_contrast = nt_xent_loss(piece_mean, ref_emb)

            # Loss 2: local alignment — each piece vs its reference patch
            loss_local = torch.tensor(0.0, device=device)
            grid = 4
            for b in range(B):
                for i in range(N):
                    gx = (i % grid)
                    gy = (i // grid) % grid
                    patch_emb = ref_enc.get_patch_embedding(
                        ref_imgs[b:b+1], gx, gy, grid
                    )
                    loss_local += F.mse_loss(
                        p_embs[b,i].unsqueeze(0), patch_emb
                    )
            loss_local /= max(B*N, 1)

            # Loss 3: edge compatibility (adjacent pieces should be similar)
            loss_edge = torch.tensor(0.0, device=device)
            n_pairs   = 0
            for b in range(B):
                for i in range(N-1):
                    # Adjacent pair
                    pred  = torch.sigmoid(edge_pred(
                        p_embs[b,i].unsqueeze(0),
                        p_embs[b,i+1].unsqueeze(0)
                    ))
                    label = torch.ones(1, device=device)
                    loss_edge += F.binary_cross_entropy(pred, label)
                    # Non-adjacent pair (random)
                    j = random.choice([k for k in range(N) if abs(k-i)>1]) if N>2 else i
                    pred2  = torch.sigmoid(edge_pred(
                        p_embs[b,i].unsqueeze(0),
                        p_embs[b,j].unsqueeze(0)
                    ))
                    label2 = torch.zeros(1, device=device)
                    loss_edge += F.binary_cross_entropy(pred2, label2)
                    n_pairs   += 2
            loss_edge /= max(n_pairs, 1)

            loss = 0.4*loss_contrast + 0.3*loss_local + 0.3*loss_edge
            loss.backward()
            torch.nn.utils.clip_grad_norm_(piece_enc.parameters(), 1.0)
            optim.step()

            total_loss += loss.item()
            n_batches  += 1

        sched.step()
        avg = total_loss / max(n_batches, 1)

        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | loss={avg:.4f}")

        if avg < best_loss:
            best_loss = avg
            torch.save(piece_enc.state_dict(),
                       os.path.join(out_dir, "piece_encoder_best.pt"))
            torch.save(ref_enc.state_dict(),
                       os.path.join(out_dir, "ref_encoder_best.pt"))
            torch.save(edge_pred.state_dict(),
                       os.path.join(out_dir, "edge_predictor_best.pt"))

    # Save final
    torch.save(piece_enc.state_dict(),
               os.path.join(out_dir, "piece_encoder_final.pt"))
    print(f"Done. Best loss: {best_loss:.4f} | Saved to {out_dir}")
    return piece_enc, ref_enc, edge_pred


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--precut_dir",
        default="/home/sahil/puzzle_rl/src/stage4_context_rl/data/precut")
    p.add_argument("--out_dir",
        default="/home/sahil/puzzle_rl/src/stage4_context_rl/models/encoders")
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--batch",      type=int,   default=8)
    p.add_argument("--lr",         type=float, default=1e-3)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train(args.precut_dir, args.out_dir, args.epochs, args.batch, args.lr, device)
