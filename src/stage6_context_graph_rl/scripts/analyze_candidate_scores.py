import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from candidate_generator import CutCandidateGenerator


def analyze_split(split_dir):
    split_dir = Path(split_dir)

    puzzle_dirs = sorted(
        [p for p in split_dir.iterdir() if p.is_dir() and (p / "metadata.json").exists()]
    )

    all_true_scores = []
    all_false_scores = []

    total_true_edges = 0
    total_true_in_top20 = 0
    total_true_in_top40 = 0
    total_true_in_top66 = 0

    false_above_true_counts = []

    for puzzle_dir in puzzle_dirs:
        gen = CutCandidateGenerator(
            puzzle_dir=str(puzzle_dir),
            top_k=66,
            seed=42,
        )

        candidates = gen.generate_candidates()

        true_scores = []
        false_scores = []

        for rank, c in enumerate(candidates):
            is_true = gen.is_true_pair(c.piece_a, c.piece_b)

            if is_true:
                true_scores.append(c.final_score)
            else:
                false_scores.append(c.final_score)

        if true_scores:
            min_true_score = min(true_scores)
            false_above_true = sum(1 for s in false_scores if s > min_true_score)
        else:
            false_above_true = 0

        total_true_edges += len(gen.true_edges)

        total_true_in_top20 += sum(
            1 for c in candidates[:20] if gen.is_true_pair(c.piece_a, c.piece_b)
        )

        total_true_in_top40 += sum(
            1 for c in candidates[:40] if gen.is_true_pair(c.piece_a, c.piece_b)
        )

        total_true_in_top66 += sum(
            1 for c in candidates[:66] if gen.is_true_pair(c.piece_a, c.piece_b)
        )

        all_true_scores.extend(true_scores)
        all_false_scores.extend(false_scores)
        false_above_true_counts.append(false_above_true)

    print("\nSplit:", split_dir)
    print("Puzzles:", len(puzzle_dirs))
    print("Total true edges:", total_true_edges)

    print("\nCandidate recall:")
    print("True edges in top 20:", total_true_in_top20, "/", total_true_edges)
    print("True edges in top 40:", total_true_in_top40, "/", total_true_edges)
    print("True edges in top 66:", total_true_in_top66, "/", total_true_edges)

    print("\nScore statistics:")
    print("Avg true score:", sum(all_true_scores) / len(all_true_scores))
    print("Avg false score:", sum(all_false_scores) / len(all_false_scores))
    print("Min true score:", min(all_true_scores))
    print("Max false score:", max(all_false_scores))

    print("\nFalse candidates above weakest true edge:")
    print("Avg per puzzle:", sum(false_above_true_counts) / len(false_above_true_counts))
    print("Max per puzzle:", max(false_above_true_counts))


def main():
    analyze_split("data/ppo_puzzles/train")
    analyze_split("data/ppo_puzzles/test")


if __name__ == "__main__":
    main()