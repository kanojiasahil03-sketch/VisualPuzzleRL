#!/usr/bin/env python3

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from candidate_generator import CutCandidateGenerator


def compute_auc(labels, scores):
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))
    except ImportError:
        pos = scores[labels == 1]
        neg = scores[labels == 0]

        if len(pos) == 0 or len(neg) == 0:
            return 0.5

        total = 0.0

        for p in pos:
            total += (neg < p).sum()
            total += 0.5 * (neg == p).sum()

        return float(total / (len(pos) * len(neg)))


def load_true_edges(puzzle_dir):
    with open(puzzle_dir / "metadata.json") as file:
        metadata = json.load(file)

    true_edges = set()

    for a, b in metadata["true_edges"]:
        a = int(a)
        b = int(b)
        true_edges.add((min(a, b), max(a, b)))

    return true_edges


def evaluate_mode(puzzle_dir, scoring_mode):
    true_edges = load_true_edges(puzzle_dir)

    candidates = CutCandidateGenerator(
        str(puzzle_dir),
        top_k=66,
        scoring_mode=scoring_mode,
    ).generate_candidates()

    scores = []
    labels = []

    for candidate in candidates:
        edge = (
            min(candidate.piece_a, candidate.piece_b),
            max(candidate.piece_a, candidate.piece_b),
        )

        scores.append(candidate.final_score)
        labels.append(1.0 if edge in true_edges else 0.0)

    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)

    auc = compute_auc(labels, scores)

    number_true = int(labels.sum())
    ranked = np.argsort(-scores)

    true_in_top_t = labels[ranked[:number_true]].sum()

    precision_at_t = (
        true_in_top_t / number_true
        if number_true > 0
        else 0.0
    )

    positive_scores = scores[labels == 1]
    negative_scores = scores[labels == 0]

    separation = (
        positive_scores.mean() - negative_scores.mean()
        if len(positive_scores) and len(negative_scores)
        else 0.0
    )

    return {
        "auc": auc,
        "precision_at_t": float(precision_at_t),
        "separation": float(separation),
        "scores": scores,
        "labels": labels,
    }


def main():
    test_dir = ROOT / "data/ppo_puzzles/test"

    if not test_dir.exists():
        raise FileNotFoundError(test_dir)

    modes = ["with_bbox", "no_bbox"]

    per_mode = {
        mode: {
            "aucs": [],
            "precision_at_t": [],
            "separations": [],
            "scores": [],
            "labels": [],
        }
        for mode in modes
    }

    puzzle_dirs = sorted(
        puzzle_dir
        for puzzle_dir in test_dir.iterdir()
        if puzzle_dir.is_dir()
        and (puzzle_dir / "metadata.json").exists()
    )

    for puzzle_dir in puzzle_dirs:
        print(f"\n{puzzle_dir.name}")

        for mode in modes:
            result = evaluate_mode(puzzle_dir, mode)

            per_mode[mode]["aucs"].append(result["auc"])
            per_mode[mode]["precision_at_t"].append(
                result["precision_at_t"]
            )
            per_mode[mode]["separations"].append(
                result["separation"]
            )
            per_mode[mode]["scores"].append(result["scores"])
            per_mode[mode]["labels"].append(result["labels"])

            print(
                f"  {mode:<10} "
                f"AUC={result['auc']:.4f} "
                f"P@T={result['precision_at_t']:.3f} "
                f"sep={result['separation']:+.4f}"
            )

    print()
    print("=" * 70)
    print("BBOX ABLATION — AGGREGATE")
    print("=" * 70)
    print(
        f"{'Mode':<15} "
        f"{'AUC':>8} "
        f"{'P@T':>8} "
        f"{'Sep':>10} "
        f"{'Per-puzzle AUC':>20}"
    )
    print("-" * 70)

    for mode in modes:
        all_scores = np.concatenate(per_mode[mode]["scores"])
        all_labels = np.concatenate(per_mode[mode]["labels"])

        aggregate_auc = compute_auc(all_labels, all_scores)
        mean_precision = np.mean(
            per_mode[mode]["precision_at_t"]
        )
        mean_separation = np.mean(
            per_mode[mode]["separations"]
        )
        mean_auc = np.mean(per_mode[mode]["aucs"])
        std_auc = np.std(per_mode[mode]["aucs"])

        print(
            f"{mode:<15} "
            f"{aggregate_auc:>8.4f} "
            f"{mean_precision:>8.3f} "
            f"{mean_separation:>+10.4f} "
            f"{mean_auc:.4f} ± {std_auc:.4f}"
        )


if __name__ == "__main__":
    main()