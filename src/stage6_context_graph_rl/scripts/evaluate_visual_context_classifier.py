#!/usr/bin/env python3
"""Evaluate handcrafted, feature-MLP and pixel/global-context compatibility."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from candidate_generator import CutCandidateGenerator
from visual_context_model import VisualContextModel, preprocess_piece


def auc_score(labels, scores):
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))
    except Exception:
        pos, neg = scores[labels == 1], scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        return float(sum((neg < p).sum() + 0.5 * (neg == p).sum() for p in pos) / (len(pos) * len(neg)))


def attr(obj, names, default=None):
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
        if isinstance(obj, dict) and name in obj and obj[name] is not None:
            return obj[name]
    return default


def resolve_existing(puzzle_dir, value):
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = puzzle_dir / path
    return str(path) if path.exists() else None


def load_puzzle(puzzle_dir):
    metadata = json.loads((puzzle_dir / "metadata.json").read_text())
    piece_ids, piece_paths, mask_paths = [], [], []
    for index, piece in enumerate(metadata.get("pieces", [])):
        pid = int(piece.get("piece_id", index))
        piece_ids.append(pid)
        image_path = resolve_existing(puzzle_dir, piece.get("piece_image_path") or piece.get("image_path") or piece.get("piece_path"))
        if image_path is None:
            options = [puzzle_dir / f"piece_{pid:03d}.png", puzzle_dir / "pieces" / f"piece_{pid:03d}.png"]
            image_path = next((str(p) for p in options if p.exists()), None)
        if image_path is None:
            raise FileNotFoundError(f"Missing image for piece {pid}")
        piece_paths.append(image_path)

        mask_path = resolve_existing(puzzle_dir, piece.get("mask_path"))
        if mask_path is None:
            options = [puzzle_dir / "masks" / f"piece_{pid:03d}.bmp", puzzle_dir / "masks" / f"piece_{pid:03d}.png"]
            mask_path = next((str(p) for p in options if p.exists()), None)
        mask_paths.append(mask_path)

    true_edges = set()
    for edge in metadata.get("true_edges", []):
        if isinstance(edge, (list, tuple)) and len(edge) >= 2:
            a, b = edge[:2]
            if isinstance(a, (list, tuple)): a = a[0]
            if isinstance(b, (list, tuple)): b = b[0]
            true_edges.update({(int(a), int(b)), (int(b), int(a))})

    generator = CutCandidateGenerator(str(puzzle_dir), top_k=len(piece_ids) * (len(piece_ids) - 1) // 2)
    candidates = generator.generate_candidates()
    return piece_ids, piece_paths, mask_paths, true_edges, candidates


def visual_scores(model, piece_ids, piece_paths, mask_paths):
    batch = torch.stack([preprocess_piece(p, mask_paths[i]) for i, p in enumerate(piece_paths)])
    embeddings = model.encode_pieces(batch)
    global_context = model.compute_global_context(embeddings)
    result = {}
    for i in range(len(piece_ids)):
        for j in range(i + 1, len(piece_ids)):
            key = tuple(sorted((piece_ids[i], piece_ids[j])))
            result[key] = model.predict_single(embeddings[i], embeddings[j], global_context)
    return result


def candidate_maps(candidates, true_edges, feature_model=None, extract_features=None):
    hand, feature, labels = {}, {}, {}
    for candidate in candidates:
        a = int(attr(candidate, ["piece_a", "piece_id_a"], -1))
        b = int(attr(candidate, ["piece_b", "piece_id_b"], -1))
        key = tuple(sorted((a, b)))
        hand[key] = float(attr(candidate, ["final_score", "score"], 0.0))
        labels[key] = float((a, b) in true_edges or (b, a) in true_edges)
        if feature_model is not None:
            feature[key] = float(feature_model.predict_proba_single(extract_features(candidate)))
    return hand, feature, labels


def metrics(scores_by_key, labels_by_key):
    keys = sorted(set(scores_by_key) & set(labels_by_key))
    scores = np.array([scores_by_key[k] for k in keys], dtype=float)
    labels = np.array([labels_by_key[k] for k in keys], dtype=float)
    order = np.argsort(-scores)
    n_true = int(labels.sum())
    k = max(n_true, 1)
    top = labels[order[:k]]
    pos, neg = scores[labels == 1], scores[labels == 0]
    return {
        "auc": auc_score(labels, scores),
        "p_at_true": float(top.mean()),
        "r_at_true": float(top.sum() / max(n_true, 1)),
        "separation": float(pos.mean() - neg.mean()) if len(pos) and len(neg) else 0.0,
        "scores": scores,
        "labels": labels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/ppo_puzzles/test")
    parser.add_argument("--visual_model", default="models/visual_context_model.pt")
    parser.add_argument("--feature_model", default="models/edge_classifier.pt")
    args = parser.parse_args()

    visual_model = VisualContextModel.load(str(ROOT / args.visual_model))
    feature_model = extract_features = None
    feature_path = ROOT / args.feature_model
    if feature_path.exists():
        from edge_classifier import EdgeClassifier, extract_candidate_features
        feature_model = EdgeClassifier.load(str(feature_path))
        extract_features = extract_candidate_features

    aggregate = {"Hand-designed": [[], []], "Visual context": [[], []]}
    if feature_model is not None:
        aggregate["Feature MLP"] = [[], []]

    rows = []
    data_dir = ROOT / args.data_dir
    for puzzle_dir in sorted(data_dir.iterdir()):
        if not puzzle_dir.is_dir() or not (puzzle_dir / "metadata.json").exists():
            continue
        try:
            piece_ids, piece_paths, mask_paths, true_edges, candidates = load_puzzle(puzzle_dir)
            visual = visual_scores(visual_model, piece_ids, piece_paths, mask_paths)
            hand, feature, labels = candidate_maps(candidates, true_edges, feature_model, extract_features)

            methods = {"Hand-designed": hand, "Visual context": visual}
            if feature_model is not None:
                methods["Feature MLP"] = feature

            print(f"\n{puzzle_dir.name}: {len(piece_ids)} pieces, {len(true_edges)//2} true edges")
            for name, score_map in methods.items():
                result = metrics(score_map, labels)
                print(f"  {name:<16} AUC={result['auc']:.4f} P@T={result['p_at_true']:.3f} R@T={result['r_at_true']:.3f} sep={result['separation']:+.4f}")
                aggregate[name][0].append(result["scores"])
                aggregate[name][1].append(result["labels"])
                rows.append((puzzle_dir.name, name, result["auc"], result["p_at_true"], result["separation"]))
        except Exception as exc:
            print(f"ERROR {puzzle_dir.name}: {exc}")

    if not rows:
        raise RuntimeError("No test puzzles were evaluated.")

    print("\nAGGREGATE")
    print(f"{'Method':<18} {'AUC':>8} {'P@T':>8} {'R@T':>8} {'Sep':>10}")
    print("-" * 56)
    for name, (score_parts, label_parts) in aggregate.items():
        result = metrics(
            {i: s for i, s in enumerate(np.concatenate(score_parts))},
            {i: y for i, y in enumerate(np.concatenate(label_parts))},
        )
        print(f"{name:<18} {result['auc']:>8.4f} {result['p_at_true']:>8.3f} {result['r_at_true']:>8.3f} {result['separation']:>+10.4f}")

    # Per-puzzle AUC mean/std is more honest than pooled AUC alone.
    print("\nPER-PUZZLE AUC")
    for name in aggregate:
        values = [row[2] for row in rows if row[1] == name]
        print(f"  {name:<16}: {np.mean(values):.4f} ± {np.std(values):.4f} over {len(values)} puzzles")


if __name__ == "__main__":
    main()
