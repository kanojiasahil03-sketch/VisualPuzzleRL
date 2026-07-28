#!/usr/bin/env python3
"""
Train the learned edge classifier on all training puzzles.

Loads each puzzle, runs CutCandidateGenerator to get candidates,
extracts raw features, labels from true_edges, and trains an MLP
with BCEWithLogitsLoss.

Usage:
    cd ~/puzzle_rl/src/stage6_context_graph_rl
    python3 scripts/train_edge_classifier.py
"""

import sys
import json
import argparse
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from candidate_generator import CutCandidateGenerator
from edge_classifier import EdgeClassifier, extract_candidate_features


def get_piece_id(candidate, primary_name, fallback_name):
    """
    Safely get piece id from CandidateConnection.

    Important:
    Do not use `or` here because piece_id can be 0.
    In Python, 0 is treated as False.
    """
    value = getattr(candidate, primary_name, None)

    if value is None:
        value = getattr(candidate, fallback_name, None)

    if value is None and isinstance(candidate, dict):
        value = candidate.get(primary_name, None)
        if value is None:
            value = candidate.get(fallback_name, None)

    return value


def load_puzzle_candidates(puzzle_dir: Path, top_k: int = 66):
    """
    Load one puzzle and return candidates and true_edges set.
    """
    metadata_path = puzzle_dir / "metadata.json"

    if not metadata_path.exists():
        return None, None

    with open(metadata_path) as f:
        metadata = json.load(f)

    true_edges_raw = metadata.get("true_edges", [])
    true_edges = set()

    for edge in true_edges_raw:
        if isinstance(edge, (list, tuple)) and len(edge) >= 2:
            a, b = edge[0], edge[1]

            # Handles either:
            # [piece_a, piece_b]
            # or [[piece_a, segment_a], [piece_b, segment_b]]
            if isinstance(a, (list, tuple)):
                a = a[0]
            if isinstance(b, (list, tuple)):
                b = b[0]

            a = int(a)
            b = int(b)

            true_edges.add((a, b))
            true_edges.add((b, a))

    try:
        gen = CutCandidateGenerator(str(puzzle_dir), top_k=top_k)

        # Your actual candidate_generator.py method is generate_candidates()
        candidates = gen.generate_candidates()

    except Exception as e:
        print(f"  ERROR generating candidates for {puzzle_dir.name}: {e}")
        return None, None

    return candidates, true_edges


def extract_dataset(data_dir: Path, top_k: int = 66):
    """
    Extract features and labels from all puzzles in data_dir.
    """
    all_features = []
    all_labels = []
    n_puzzles = 0

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    puzzle_dirs = sorted(data_dir.iterdir())

    for puzzle_dir in puzzle_dirs:
        if not puzzle_dir.is_dir():
            continue

        if not (puzzle_dir / "metadata.json").exists():
            continue

        candidates, true_edges = load_puzzle_candidates(puzzle_dir, top_k)

        if candidates is None:
            continue

        n_puzzles += 1

        for cand in candidates:
            feat = extract_candidate_features(cand)

            piece_a = get_piece_id(cand, "piece_a", "piece_id_a")
            piece_b = get_piece_id(cand, "piece_b", "piece_id_b")

            if piece_a is None or piece_b is None:
                continue

            piece_a = int(piece_a)
            piece_b = int(piece_b)

            is_true = 1.0 if (piece_a, piece_b) in true_edges else 0.0

            all_features.append(feat)
            all_labels.append(is_true)

    features = np.array(all_features, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.float32)

    n_pos = int(labels.sum()) if len(labels) > 0 else 0
    n_neg = len(labels) - n_pos

    stats = {
        "n_puzzles": n_puzzles,
        "n_candidates": len(labels),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "pos_ratio": n_pos / max(len(labels), 1),
    }

    return features, labels, stats


def compute_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """
    Compute AUC-ROC.
    Uses sklearn if available, otherwise manual fallback.
    """
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(labels, scores))
    except Exception:
        pass

    pos = scores[labels == 1]
    neg = scores[labels == 0]

    if len(pos) == 0 or len(neg) == 0:
        return 0.5

    auc = 0.0

    for p in pos:
        auc += (neg < p).sum() + 0.5 * (neg == p).sum()

    auc /= len(pos) * len(neg)

    return float(auc)


def print_ranking_metrics(scores: np.ndarray, labels: np.ndarray, name: str):
    """
    Print Precision@K, Recall@K, AUC and score separation.
    """
    sorted_idx = np.argsort(-scores)
    sorted_labels = labels[sorted_idx]
    total_pos = labels.sum()

    print(f"\n  {name}:")
    print(f"  {'K':>4}  {'Prec@K':>8}  {'Rec@K':>8}  {'TP':>4}/{'Pos':>4}")

    for k in [20, 25, 30, 40, 50]:
        if k > len(sorted_labels):
            continue

        tp = sorted_labels[:k].sum()
        precision = tp / k
        recall = tp / max(total_pos, 1)

        print(
            f"  {k:>4}  {precision:>8.3f}  {recall:>8.3f}  {int(tp):>4}/{int(total_pos):>4}"
        )

    auc = compute_auc(labels, scores)
    print(f"  AUC: {auc:.4f}")

    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]

    if len(pos_scores) > 0 and len(neg_scores) > 0:
        print(f"  Avg true score:  {pos_scores.mean():.4f} ± {pos_scores.std():.4f}")
        print(f"  Avg false score: {neg_scores.mean():.4f} ± {neg_scores.std():.4f}")
        print(f"  Separation:      {pos_scores.mean() - neg_scores.mean():+.4f}")


def train(args):
    data_dir = ROOT / args.data_dir
    save_path = ROOT / args.save

    print("=" * 60)
    print("Edge Classifier Training")
    print("=" * 60)
    print(f"Data dir:  {data_dir}")
    print(f"Save to:   {save_path}")
    print(f"Epochs:    {args.epochs}")
    print(f"LR:        {args.lr}")
    print()

    print("Extracting features from training puzzles...")
    features, labels, stats = extract_dataset(data_dir, top_k=args.top_k)

    print(f"  Puzzles:    {stats['n_puzzles']}")
    print(f"  Candidates: {stats['n_candidates']}")
    print(f"  Positive:   {stats['n_positive']} ({stats['pos_ratio']:.1%})")
    print(f"  Negative:   {stats['n_negative']} ({1 - stats['pos_ratio']:.1%})")

    if len(features) == 0:
        print()
        print("ERROR: No candidates extracted.")
        print("Check:")
        print("  1. data/ppo_puzzles/train exists")
        print("  2. puzzle folders contain metadata.json")
        print("  3. CutCandidateGenerator.generate_candidates() works")
        return

    print(f"  Features:   {features.shape[1]}")
    print()

    print("Feature statistics:")
    feature_names = [
        "boundary_score",
        "colour_score",
        "texture_score",
        "context_score",
        "geometry_score",
        "uncertainty",
    ]

    for i, name in enumerate(feature_names):
        if i >= features.shape[1]:
            continue

        pos_vals = features[labels == 1, i]
        neg_vals = features[labels == 0, i]

        if len(pos_vals) == 0 or len(neg_vals) == 0:
            continue

        print(
            f"  {name:20s} "
            f"true={pos_vals.mean():.3f}±{pos_vals.std():.3f} "
            f"false={neg_vals.mean():.3f}±{neg_vals.std():.3f} "
            f"gap={pos_vals.mean() - neg_vals.mean():+.3f}"
        )

    print()

    # Train/validation split
    n = len(features)
    rng = np.random.RandomState(42)
    indices = rng.permutation(n)

    split = int(0.8 * n)
    train_idx = indices[:split]
    val_idx = indices[split:]

    X_train = torch.tensor(features[train_idx], dtype=torch.float32)
    y_train = torch.tensor(labels[train_idx], dtype=torch.float32)

    X_val = torch.tensor(features[val_idx], dtype=torch.float32)
    y_val = torch.tensor(labels[val_idx], dtype=torch.float32)

    n_pos = y_train.sum().item()
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)

    print(f"pos_weight: {pos_weight.item():.2f} ({int(n_pos)} pos vs {int(n_neg)} neg)")
    print()

    model = EdgeClassifier(input_dim=features.shape[1])

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    # Some PyTorch versions do not support verbose argument.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=20,
        factor=0.5,
    )

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state = None

    print(
        f"{'Epoch':>6} {'Train Loss':>11} {'Val Loss':>10} "
        f"{'Val Acc':>8} {'Val Prec':>9} {'Val Rec':>8} {'Val AUC':>8}"
    )
    print("-" * 75)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:
            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(xb)

        train_loss /= len(X_train)

        model.eval()

        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, y_val).item()
            val_probs = torch.sigmoid(val_logits)
            val_preds = (val_probs > 0.5).float()

            acc = (val_preds == y_val).float().mean().item()

            tp = (val_preds * y_val).sum().item()
            pred_pos = val_preds.sum().item()
            actual_pos = y_val.sum().item()

            precision = tp / max(pred_pos, 1)
            recall = tp / max(actual_pos, 1)

            auc = compute_auc(y_val.numpy(), val_probs.numpy())

        scheduler.step(val_loss)

        if epoch <= 5 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"{epoch:>6d} {train_loss:>11.4f} {val_loss:>10.4f} "
                f"{acc:>8.3f} {precision:>9.3f} {recall:>8.3f} {auc:>8.3f}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))

    print()
    print("=" * 60)
    print("Final Evaluation on Validation Set")
    print("=" * 60)

    model.eval()

    with torch.no_grad():
        val_probs = model.predict_proba_batch(X_val).numpy()
        val_labels = y_val.numpy()

    print_ranking_metrics(val_probs, val_labels, "Learned Classifier")

    print()
    print("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train edge classifier")

    parser.add_argument("--data_dir", default="data/ppo_puzzles/train")
    parser.add_argument("--save", default="models/edge_classifier.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--top_k", type=int, default=66)

    args = parser.parse_args()

    train(args)
