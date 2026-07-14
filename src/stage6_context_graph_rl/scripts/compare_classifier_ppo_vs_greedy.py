#!/usr/bin/env python3
"""
Compare greedy strategies using hand-designed and learned classifier scores.

This script compares:
1. Greedy using hand-designed final_score
2. Greedy using learned classifier probability

Usage:
    cd ~/puzzle_rl/src/stage6_context_graph_rl
    python3 scripts/compare_classifier_ppo_vs_greedy.py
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


def get_attr(obj, names, default=None):
    """
    Safely get attribute from object or dict.

    Important:
    Do not use `or` for piece ids because piece_id can be 0.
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


def load_true_edges(metadata_path: Path):
    """
    Load true_edges from metadata.json.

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

    return true_edges, metadata


def load_puzzle(puzzle_dir: Path, top_k: int = 66):
    """
    Load puzzle metadata and candidates.
    """
    metadata_path = puzzle_dir / "metadata.json"

    if not metadata_path.exists():
        return None

    true_edges, metadata = load_true_edges(metadata_path)

    gen = CutCandidateGenerator(str(puzzle_dir), top_k=top_k)

    # Your candidate_generator.py method is generate_candidates()
    candidates = gen.generate_candidates()

    num_pieces = int(metadata.get("num_pieces", 12))
    expected_edges = len(true_edges) // 2

    return candidates, true_edges, num_pieces, expected_edges


def score_candidate(candidate, score_key="final_score", classifier=None, alpha=0.75):
    final_score = float(
        get_attr(candidate, ["final_score", "score"], 0.0)
    )

    if score_key == "learned_prob":
        if classifier is None:
            return 0.0

        features = extract_candidate_features(candidate)
        return float(classifier.predict_proba_single(features))

    if score_key == "hybrid":
        if classifier is None:
            return final_score

        features = extract_candidate_features(candidate)
        learned_prob = float(
            classifier.predict_proba_single(features)
        )

        return (
            alpha * final_score
            + (1.0 - alpha) * learned_prob
        )

    return final_score

# def score_candidate(candidate, score_key="final_score", classifier=None):
#     """
#     Return score for a candidate.

#     score_key:
#         final_score
#         learned_prob
#     """
#     if score_key == "learned_prob":
#         if classifier is None:
#             return 0.0

#         features = extract_candidate_features(candidate)
#         return float(classifier.predict_proba_single(features))

#     return float(get_attr(candidate, ["final_score", "score"], 0.0))


def run_greedy(candidates, true_edges, score_key="final_score", classifier=None, wrong_budget=10, alpha=0.75):
    """
    Greedy strategy:
    sort candidates by selected score, then accept until solved or wrong budget is reached.
    """
    scored = []

    for cand in candidates:
        piece_a = get_attr(cand, ["piece_a", "piece_id_a"], None)
        piece_b = get_attr(cand, ["piece_b", "piece_id_b"], None)

        if piece_a is None or piece_b is None:
            continue

        piece_a = int(piece_a)
        piece_b = int(piece_b)

        score = score_candidate(
            cand,
            score_key=score_key,
            classifier=classifier,
            alpha=alpha,
        )

        scored.append((score, piece_a, piece_b, cand))

    scored.sort(key=lambda x: -x[0])

    accepted = set()
    correct = 0
    wrong = 0
    steps = 0

    total_true = len(true_edges) // 2

    for score, piece_a, piece_b, cand in scored:
        edge_key = (min(piece_a, piece_b), max(piece_a, piece_b))

        if edge_key in accepted:
            continue

        accepted.add(edge_key)
        steps += 1

        is_correct = (piece_a, piece_b) in true_edges

        if is_correct:
            correct += 1

            if correct >= total_true:
                break
        else:
            wrong += 1

            if wrong >= wrong_budget:
                break

    solved = correct >= total_true

    precision = correct / max(correct + wrong, 1)
    recall = correct / max(total_true, 1)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        "solved": solved,
        "correct": correct,
        "wrong": wrong,
        "steps": steps,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_true": total_true,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare greedy strategies")

    parser.add_argument("--data_dir", default="data/ppo_puzzles/test")
    parser.add_argument("--classifier", default="models/edge_classifier.pt")
    parser.add_argument("--top_k", type=int, default=66)
    parser.add_argument("--wrong_budget", type=int, default=10)

    args = parser.parse_args()

    data_dir = ROOT / args.data_dir
    classifier_path = ROOT / args.classifier

    print("=" * 70)
    print("Strategy Comparison: Hand-Designed vs Learned Classifier")
    print("=" * 70)
    print(f"Data:       {data_dir}")
    print(f"Classifier: {classifier_path}")
    print(f"Top K:      {args.top_k}")
    print(f"Wrong budg: {args.wrong_budget}")
    print()

    if not data_dir.exists():
        print(f"ERROR: data directory not found: {data_dir}")
        return

    classifier = None

    if classifier_path.exists():
        classifier = EdgeClassifier.load(str(classifier_path))
    else:
        print(f"WARNING: classifier not found: {classifier_path}")
        print("Only hand-designed greedy will run.")
        print()


    strategies = {
        "Greedy hand-designed": {
            "score_key": "final_score",
            "classifier": None,
            "alpha": 1.0,
        },
        "Greedy learned prob": {
            "score_key": "learned_prob",
            "classifier": classifier,
            "alpha": 0.0,
        },
        "Hybrid 75% hand": {
            "score_key": "hybrid",
            "classifier": classifier,
            "alpha": 0.75,
        },
        "Hybrid 50% hand": {
            "score_key": "hybrid",
            "classifier": classifier,
            "alpha": 0.50,
        },
        "Hybrid 25% hand": {
            "score_key": "hybrid",
            "classifier": classifier,
            "alpha": 0.25,
        },
    }   
    # strategies = {
    #     "Greedy hand-designed": {
    #         "score_key": "final_score",
    #         "classifier": None,
    #     },
    # }

    if classifier is not None:
        strategies["Greedy learned prob"] = {
            "score_key": "learned_prob",
            "classifier": classifier,
        }

    all_results = {name: [] for name in strategies}
    puzzle_names = []

    puzzle_dirs = sorted(data_dir.iterdir())

    for puzzle_dir in puzzle_dirs:
        if not puzzle_dir.is_dir():
            continue

        if not (puzzle_dir / "metadata.json").exists():
            continue

        try:
            loaded = load_puzzle(puzzle_dir, top_k=args.top_k)

            if loaded is None:
                continue

            candidates, true_edges, num_pieces, expected_edges = loaded

        except Exception as e:
            print(f"  ERROR loading {puzzle_dir.name}: {e}")
            continue

        puzzle_names.append(puzzle_dir.name)

        for strategy_name, strategy_cfg in strategies.items():
            result = run_greedy(
                candidates=candidates,
                true_edges=true_edges,
                score_key=strategy_cfg["score_key"],
                classifier=strategy_cfg["classifier"],
                wrong_budget=args.wrong_budget,
                alpha=strategy_cfg.get("alpha", 1.0),
            )

            all_results[strategy_name].append(result)

    if not puzzle_names:
        print("ERROR: no puzzles evaluated.")
        return

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(
        f"{'Strategy':<28} "
        f"{'Solved':>8} "
        f"{'Correct':>8} "
        f"{'Wrong':>8} "
        f"{'Steps':>8} "
        f"{'Prec':>8} "
        f"{'Rec':>8} "
        f"{'F1':>8}"
    )
    print("-" * 90)

    for strategy_name, results in all_results.items():
        if not results:
            continue

        n = len(results)

        solved_rate = sum(r["solved"] for r in results) / n
        avg_correct = np.mean([r["correct"] for r in results])
        avg_wrong = np.mean([r["wrong"] for r in results])
        avg_steps = np.mean([r["steps"] for r in results])
        avg_precision = np.mean([r["precision"] for r in results])
        avg_recall = np.mean([r["recall"] for r in results])
        avg_f1 = np.mean([r["f1"] for r in results])

        print(
            f"{strategy_name:<28} "
            f"{solved_rate:>8.1%} "
            f"{avg_correct:>8.2f} "
            f"{avg_wrong:>8.2f} "
            f"{avg_steps:>8.2f} "
            f"{avg_precision:>8.3f} "
            f"{avg_recall:>8.3f} "
            f"{avg_f1:>8.3f}"
        )

    print()
    print("=" * 70)
    print("PER-PUZZLE DETAIL")
    print("=" * 70)

    strategy_names = list(all_results.keys())

    for i, puzzle_name in enumerate(puzzle_names):
        line = f"{puzzle_name}: "

        for strategy_name in strategy_names:
            result = all_results[strategy_name][i]
            mark = "✓" if result["solved"] else "✗"
            short_name = "hand" if "hand" in strategy_name else "learn"

            line += (
                f"{short_name}="
                f"{result['correct']}/{result['total_true']}{mark} "
                f"w={result['wrong']} "
            )

        print(line)


if __name__ == "__main__":
    main()