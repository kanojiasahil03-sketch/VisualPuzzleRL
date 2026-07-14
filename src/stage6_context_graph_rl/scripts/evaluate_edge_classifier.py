#!/usr/bin/env python3
"""
Evaluate edge classifier vs hand-designed final_score on test puzzles.

Compares ranking quality between:
1. Hand-designed final_score
2. Learned classifier probability

Usage:
    cd ~/puzzle_rl/src/stage6_context_graph_rl
    python3 scripts/evaluate_edge_classifier.py
"""

import sys
import json
import argparse
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from candidate_generator import CutCandidateGenerator
from edge_classifier import EdgeClassifier, extract_candidate_features


def get_attr_safe(obj, names, default=0.0):
    """
    Safely get attribute from object or dict.
    """
    for name in names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val

        if isinstance(obj, dict) and name in obj:
            val = obj[name]
            if val is not None:
                return val

    return default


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


def load_true_edges(metadata_path: Path):
    """
    Load true edges from metadata.json.

    Stores both directions:
        (a, b) and (b, a)
    """
    with open(metadata_path) as f:
        metadata = json.load(f)

    true_edges_raw = metadata.get("true_edges", [])
    true_edges = set()

    for edge in true_edges_raw:
        if isinstance(edge, (list, tuple)) and len(edge) >= 2:
            a, b = edge[0], edge[1]

            # Handles:
            # [a, b]
            # or [[a, seg_a], [b, seg_b]]
            if isinstance(a, (list, tuple)):
                a = a[0]

            if isinstance(b, (list, tuple)):
                b = b[0]

            a = int(a)
            b = int(b)

            true_edges.add((a, b))
            true_edges.add((b, a))

    return true_edges


def evaluate_puzzle(puzzle_dir: Path, model: EdgeClassifier, top_k: int = 66):
    """
    Evaluate one puzzle.
    """
    metadata_path = puzzle_dir / "metadata.json"

    if not metadata_path.exists():
        return None

    true_edges = load_true_edges(metadata_path)

    try:
        gen = CutCandidateGenerator(str(puzzle_dir), top_k=top_k)

        # Your candidate_generator.py method is generate_candidates()
        candidates = gen.generate_candidates()

    except Exception as e:
        print(f"  ERROR loading {puzzle_dir.name}: {e}")
        return None

    if not candidates:
        return None

    features_list = []
    labels_list = []
    final_scores = []

    for cand in candidates:
        feat = extract_candidate_features(cand)

        piece_a = get_attr_safe(cand, ["piece_a", "piece_id_a"], None)
        piece_b = get_attr_safe(cand, ["piece_b", "piece_id_b"], None)

        if piece_a is None or piece_b is None:
            continue

        piece_a = int(piece_a)
        piece_b = int(piece_b)

        is_true = 1.0 if (piece_a, piece_b) in true_edges else 0.0

        final_score = float(
            get_attr_safe(cand, ["final_score", "score"], 0.0)
        )

        features_list.append(feat)
        labels_list.append(is_true)
        final_scores.append(final_score)

    if len(features_list) == 0:
        return None

    features = np.array(features_list, dtype=np.float32)
    labels = np.array(labels_list, dtype=np.float32)
    final_scores = np.array(final_scores, dtype=np.float32)

    learned_probs = model.predict_proba_numpy(features)

    return {
        "name": puzzle_dir.name,
        "labels": labels,
        "final_scores": final_scores,
        "learned_probs": learned_probs,
        "n_candidates": len(labels),
        "n_true": int(labels.sum()),
    }


def print_ranking_table(scores, labels, name, ks=(20, 25, 30, 40)):
    sorted_idx = np.argsort(-scores)
    sorted_labels = labels[sorted_idx]
    total_pos = labels.sum()

    print(f"\n  {name}:")
    print(f"  {'K':>4}  {'Prec@K':>8}  {'Rec@K':>8}  {'TP':>4}/{'Pos':>4}")

    for k in ks:
        if k > len(sorted_labels):
            continue

        tp = sorted_labels[:k].sum()
        precision = tp / k
        recall = tp / max(total_pos, 1)

        print(
            f"  {k:>4}  {precision:>8.3f}  {recall:>8.3f}  "
            f"{int(tp):>4}/{int(total_pos):>4}"
        )

    auc = compute_auc(labels, scores)
    print(f"  AUC: {auc:.4f}")

    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]

    if len(pos_scores) > 0 and len(neg_scores) > 0:
        print(f"  Avg true score:  {pos_scores.mean():.4f} ± {pos_scores.std():.4f}")
        print(f"  Avg false score: {neg_scores.mean():.4f} ± {neg_scores.std():.4f}")
        print(f"  Separation:      {pos_scores.mean() - neg_scores.mean():+.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate edge classifier")

    parser.add_argument("--data_dir", default="data/ppo_puzzles/test")
    parser.add_argument("--model", default="models/edge_classifier.pt")
    parser.add_argument("--top_k", type=int, default=66)

    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    model_path = ROOT / args.model

    print("=" * 60)
    print("Edge Classifier Evaluation")
    print("=" * 60)
    print(f"Data:  {data_dir}")
    print(f"Model: {model_path}")
    print()

    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}")
        print("Run first:")
        print("  python3 scripts/train_edge_classifier.py")
        return

    model = EdgeClassifier.load(str(model_path))

    all_labels = []
    all_final_scores = []
    all_learned_probs = []
    puzzle_results = []

    if not data_dir.exists():
        print(f"ERROR: Data directory not found: {data_dir}")
        return

    puzzle_dirs = sorted(data_dir.iterdir())

    for puzzle_dir in puzzle_dirs:
        if not puzzle_dir.is_dir():
            continue

        if not (puzzle_dir / "metadata.json").exists():
            continue

        result = evaluate_puzzle(puzzle_dir, model, args.top_k)

        if result is None:
            continue

        puzzle_results.append(result)
        all_labels.append(result["labels"])
        all_final_scores.append(result["final_scores"])
        all_learned_probs.append(result["learned_probs"])

        final_auc = compute_auc(result["labels"], result["final_scores"])
        learned_auc = compute_auc(result["labels"], result["learned_probs"])

        print(
            f"  {result['name']}: {result['n_true']} true edges / "
            f"{result['n_candidates']} candidates  "
            f"AUC: final={final_auc:.3f} learned={learned_auc:.3f}"
        )

    if not puzzle_results:
        print("ERROR: No puzzles evaluated.")
        return

    all_labels = np.concatenate(all_labels)
    all_final_scores = np.concatenate(all_final_scores)
    all_learned_probs = np.concatenate(all_learned_probs)

    print()
    print("=" * 60)
    print(f"AGGREGATE RESULTS ({len(puzzle_results)} puzzles)")
    print("=" * 60)
    print(f"Total candidates: {len(all_labels)}")
    print(f"Total true edges: {int(all_labels.sum())}")
    print(f"True edge ratio:  {all_labels.mean():.3f}")

    print_ranking_table(
        all_final_scores,
        all_labels,
        "Hand-Designed final_score",
    )

    print_ranking_table(
        all_learned_probs,
        all_labels,
        "Learned Classifier P(true)",
    )

    print()
    print("=" * 60)
    print("COMPARISON TABLE")
    print("=" * 60)
    print(f"{'Metric':<25} {'Hand-Designed':>14} {'Learned':>14} {'Delta':>10}")
    print("-" * 65)

    for k in [20, 25, 30, 40]:
        if k > len(all_labels):
            continue

        idx_final = np.argsort(-all_final_scores)
        tp_final = all_labels[idx_final[:k]].sum()
        precision_final = tp_final / k

        idx_learned = np.argsort(-all_learned_probs)
        tp_learned = all_labels[idx_learned[:k]].sum()
        precision_learned = tp_learned / k

        print(
            f"Precision@{k:<15} "
            f"{precision_final:>14.3f} "
            f"{precision_learned:>14.3f} "
            f"{precision_learned - precision_final:>+10.3f}"
        )

    auc_final = compute_auc(all_labels, all_final_scores)
    auc_learned = compute_auc(all_labels, all_learned_probs)

    print(
        f"{'AUC':<25} "
        f"{auc_final:>14.4f} "
        f"{auc_learned:>14.4f} "
        f"{auc_learned - auc_final:>+10.4f}"
    )

    sep_final = (
        all_final_scores[all_labels == 1].mean()
        - all_final_scores[all_labels == 0].mean()
    )

    sep_learned = (
        all_learned_probs[all_labels == 1].mean()
        - all_learned_probs[all_labels == 0].mean()
    )

    print(
        f"{'Score Separation':<25} "
        f"{sep_final:>14.4f} "
        f"{sep_learned:>14.4f} "
        f"{sep_learned - sep_final:>+10.4f}"
    )

    print()

    winner = "Learned" if auc_learned > auc_final else "Hand-Designed"
    print(f"Winner by AUC: {winner}")


if __name__ == "__main__":
    main()