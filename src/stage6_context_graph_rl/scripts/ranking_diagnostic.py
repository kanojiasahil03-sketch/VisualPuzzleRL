import sys, json, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from puzzle_env_combined_flat_reward import CutPuzzleEnv


def diagnose_puzzle(env):
    """Full ranking diagnostic for one puzzle."""

    candidates = list(env.current_candidates)
    probs = np.asarray(env.combined_probabilities, dtype=np.float32)

    if len(candidates) != len(probs):
        raise ValueError(
            f"Candidate/probability mismatch: "
            f"{len(candidates)} candidates vs {len(probs)} probabilities"
        )

    # Explicitly sort by classifier confidence (highest first)
    ranked_idx = np.argsort(-probs)

    candidates = [candidates[i] for i in ranked_idx]
    probs = probs[ranked_idx]

    assert np.all(probs[:-1] >= probs[1:]), "Probabilities are not sorted"

    n_true = len(env.true_edges)

    # Where are true edges in the ranked list?
    true_positions = []
    labels = []
    for i, c in enumerate(candidates):
        is_true = env.generator.is_true_pair(c.piece_a, c.piece_b)
        labels.append(is_true)
        if is_true:
            true_positions.append(i)

    labels = np.array(labels)
    last_true_pos = max(true_positions) if true_positions else -1
    false_before_last = sum(1 for i in range(last_true_pos + 1) if not labels[i])

    # Precision/Recall at various K
    pr_at_k = {}
    for k in [5, 10, 15, 20, 25, 30, 40, 50, 66]:
        if k > len(labels):
            continue
        tp = labels[:k].sum()
        pr_at_k[k] = {
            "precision": tp / k,
            "recall": tp / max(n_true, 1),
            "tp": int(tp),
        }

    # Best F1 across all cutoffs
    best_f1 = 0
    best_k = 0
    for k in range(1, len(labels) + 1):
        tp = labels[:k].sum()
        prec = tp / k
        rec = tp / max(n_true, 1)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_k = k

    return {
        "n_true": n_true,
        "true_in_candidates": len(true_positions),
        "true_positions": true_positions,
        "last_true_pos": last_true_pos,
        "false_before_last": false_before_last,
        "ranking_solvable_with_budget_12": false_before_last <= 12,
        "pr_at_k": pr_at_k,
        "best_f1": best_f1,
        "best_k": best_k,
    }


def main():
    for split in ["test", "train"]:
        data_dir = Path(f"data/ppo_puzzles/{split}")
        if not data_dir.exists():
            continue
        puzzle_dirs = sorted(
            p
            for p in data_dir.iterdir()
            if p.is_dir() and (p / "metadata.json").exists()
        )

        print(f"\n{'='*70}")
        print(f"RANKING DIAGNOSTIC — {split.upper()} ({len(puzzle_dirs)} puzzles)")
        print(f"{'='*70}")

        all_results = []
        for pd in puzzle_dirs:
            try:
                env = CutPuzzleEnv(
                    puzzle_dir=str(pd),
                    visual_model_path="models/visual_context_clean_split.pt",
                    combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",
                )
                env.reset()
                result = diagnose_puzzle(env)
                result["name"] = pd.name
                all_results.append(result)
            except Exception as e:
                print(f"  ERROR {pd.name}: {e}")

        # Experiment 1: Candidate coverage
        print(f"\n--- Experiment 1: Candidate Coverage ---")
        missing = [r for r in all_results if r["true_in_candidates"] < r["n_true"]]
        print(
            f"  Puzzles with all true edges in candidates: "
            f"{len(all_results) - len(missing)}/{len(all_results)}"
        )
        if missing:
            for r in missing:
                print(
                    f"    {r['name']}: {r['true_in_candidates']}/{r['n_true']} true edges found"
                )

        # Experiment 2: Ranking quality
        print(f"\n--- Experiment 2: Ranking Quality ---")
        print(
            f"  {'Puzzle':<14} {'True':>5} {'Last@':>6} {'FalseB4':>8} "
            f"{'Solvable':>9} {'P@10':>6} {'P@20':>6} {'BestF1':>7} {'@K':>4}"
        )
        print(f"  {'-'*64}")
        for r in all_results:
            p10 = r["pr_at_k"].get(10, {}).get("precision", 0)
            p20 = r["pr_at_k"].get(20, {}).get("precision", 0)
            solv = "YES" if r["ranking_solvable_with_budget_12"] else "NO"
            print(
                f"  {r['name']:<14} {r['n_true']:>5} {r['last_true_pos']:>6} "
                f"{r['false_before_last']:>8} {solv:>9} {p10:>6.2f} {p20:>6.2f} "
                f"{r['best_f1']:>7.3f} {r['best_k']:>4}"
            )

        # Aggregates
        n = len(all_results)
        solvable = sum(1 for r in all_results if r["ranking_solvable_with_budget_12"])
        avg_last = np.mean([r["last_true_pos"] for r in all_results])
        avg_false_before = np.mean([r["false_before_last"] for r in all_results])
        avg_best_f1 = np.mean([r["best_f1"] for r in all_results])

        print(f"\n  AGGREGATE:")
        print(f"    Solvable under budget 12: {solvable}/{n} ({solvable/n:.0%})")
        print(f"    Avg last true edge position: {avg_last:.1f}")
        print(f"    Avg false edges before last true: {avg_false_before:.1f}")
        print(f"    Avg best achievable F1: {avg_best_f1:.3f}")

        for k in [5, 10, 15, 20, 25]:
            avg_p = np.mean(
                [r["pr_at_k"].get(k, {}).get("precision", 0) for r in all_results]
            )
            avg_r = np.mean(
                [r["pr_at_k"].get(k, {}).get("recall", 0) for r in all_results]
            )
            print(f"    P@{k:2d}={avg_p:.3f}  R@{k:2d}={avg_r:.3f}")

        # Solvability at different budgets
        print(f"\n  SOLVABILITY BY WRONG BUDGET:")
        for budget in [3, 6, 9, 12, 15, 20, 30]:
            s = sum(1 for r in all_results if r["false_before_last"] <= budget)
            print(f"    Budget {budget:2d}: {s}/{n} solvable ({s/n:.0%})")


if __name__ == "__main__":
    main()
