#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from candidate_generator import CutCandidateGenerator
from combined_edge_classifier import CombinedEdgeClassifier, candidate_feature_vector
from visual_context_model import VisualContextModel, preprocess_piece

Pair = Tuple[int, int]

def edge_key(a: int, b: int) -> Pair:
    return (min(int(a), int(b)), max(int(a), int(b)))

def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))
    except Exception:
        pos, neg = scores[labels == 1], scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        total = sum((neg < p).sum() + 0.5 * (neg == p).sum() for p in pos)
        return float(total / (len(pos) * len(neg)))

def load_metadata(puzzle_dir: Path) -> dict:
    with open(puzzle_dir / "metadata.json") as f:
        return json.load(f)

def resolve_piece_files(puzzle_dir: Path, metadata: dict):
    ids, images, masks = [], [], []
    for piece in metadata["pieces"]:
        pid = int(piece["piece_id"])
        ip = puzzle_dir / piece["piece_image_path"]
        mp = puzzle_dir / piece["mask_path"]
        if not ip.exists(): raise FileNotFoundError(ip)
        if not mp.exists(): raise FileNotFoundError(mp)
        ids.append(pid); images.append(str(ip)); masks.append(str(mp))
    return ids, images, masks

def visual_probabilities(model, ids, images, masks, device):
    batch = torch.stack([preprocess_piece(i, m) for i, m in zip(images, masks)]).to(device)
    model.encoder.to(device).eval()
    with torch.no_grad():
        emb = model.encode_pieces(batch).cpu()
        zg = model.compute_global_context(emb)
    out: Dict[Pair, float] = {}
    for i, a in enumerate(ids):
        for j in range(i + 1, len(ids)):
            b = ids[j]
            out[edge_key(a, b)] = model.predict_single(emb[i], emb[j], zg)
    return out

def build_split(split_dir: Path, visual_model, device: str, name: str):
    feats, labels, sources = [], [], set()
    for pdir in sorted(split_dir.iterdir()):
        if not pdir.is_dir() or not (pdir/"metadata.json").exists():
            continue
        meta = load_metadata(pdir)
        source = str(meta.get("source_image", "UNKNOWN"))
        sources.add(source)
        ids, images, masks = resolve_piece_files(pdir, meta)
        true_edges = {edge_key(a,b) for a,b in meta["true_edges"]}
        vprobs = visual_probabilities(visual_model, ids, images, masks, device)
        candidates = CutCandidateGenerator(
            str(pdir), top_k=66, scoring_mode="no_bbox"
        ).generate_candidates()
        for c in candidates:
            pair = edge_key(c.piece_a, c.piece_b)
            feats.append(candidate_feature_vector(c, vprobs[pair]))
            labels.append(1.0 if pair in true_edges else 0.0)
        print(f"{name}/{pdir.name}: {len(candidates)} pairs, {len(true_edges)} positives, source={source}")
    if not feats:
        raise RuntimeError(f"No examples loaded from {split_dir}")
    return (
        torch.tensor(np.stack(feats), dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
        sources,
    )

def metrics(labels, probs):
    preds = (probs >= 0.5).astype(np.float32)
    tp = float(((preds == 1) & (labels == 1)).sum())
    precision = tp / max(float((preds == 1).sum()), 1.0)
    recall = tp / max(float((labels == 1).sum()), 1.0)
    return auc_score(labels, probs), precision, recall

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default="data/ppo_puzzles/train")
    ap.add_argument("--val_dir", default="data/ppo_puzzles/validation")
    ap.add_argument("--visual_model", default="models/visual_context_clean_split.pt")
    ap.add_argument("--save", default="models/combined_resnet_no_bbox.pt")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train_dir, val_dir = ROOT/args.train_dir, ROOT/args.val_dir
    visual_path, save_path = ROOT/args.visual_model, ROOT/args.save
    for p in (train_dir, val_dir, visual_path):
        if not p.exists(): raise FileNotFoundError(p)

    visual_model = VisualContextModel.load(str(visual_path))
    visual_model.eval()

    print("\nBuilding training set...")
    Xtr, ytr, tr_sources = build_split(train_dir, visual_model, args.device, "train")
    print("\nBuilding validation set...")
    Xv, yv, va_sources = build_split(val_dir, visual_model, args.device, "validation")

    overlap = tr_sources & va_sources
    if overlap:
        raise RuntimeError(f"Train/validation source leakage: {sorted(overlap)}")

    print(f"\nTrain: {len(Xtr)} pairs from {len(tr_sources)} sources")
    print(f"Val:   {len(Xv)} pairs from {len(va_sources)} sources")
    print("No train/validation source overlap.")

    model = CombinedEdgeClassifier()
    pos = float(ytr.sum()); neg = float(len(ytr)-pos)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/max(pos,1.0)]))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=15, factor=0.5
    )
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True)

    best_loss, best_state = float("inf"), None
    for epoch in range(1, args.epochs+1):
        model.train(); total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optimizer.step()
            total += float(loss.item()) * len(xb)
        tr_loss = total/len(Xtr)

        model.eval()
        with torch.no_grad():
            logits = model(Xv)
            va_loss = float(criterion(logits, yv).item())
            probs = torch.sigmoid(logits).numpy()
        auc, prec, rec = metrics(yv.numpy(), probs)
        scheduler.step(va_loss)

        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch <= 5 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d} train={tr_loss:.4f} val={va_loss:.4f} AUC={auc:.4f} P={prec:.3f} R={rec:.3f}")

    if best_state is None:
        raise RuntimeError("No checkpoint produced")
    model.load_state_dict(best_state)
    model.save(save_path)
    print(f"Best validation loss: {best_loss:.4f}")

if __name__ == "__main__":
    main()
