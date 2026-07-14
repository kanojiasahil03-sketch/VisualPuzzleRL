import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from candidate_generator import CutCandidateGenerator

gen = CutCandidateGenerator(
    puzzle_dir="data/ppo_puzzles/puzzle_001",
    top_k=66,
    seed=42,
)

candidates = gen.generate_candidates()

print("Pieces:", len(gen.pieces))
print("True edges:", len(gen.true_edges))
print("Candidates:", len(candidates))

true_count = 0

print("\nTop 20 candidates:")
for c in candidates[:20]:
    is_true = gen.is_true_pair(c.piece_a, c.piece_b)
    if is_true:
        true_count += 1

    print(
        f"id={c.candidate_id:03d} "
        f"{c.piece_a}-{c.piece_b} "
        f"score={c.final_score:.3f} "
        f"uncertainty={c.uncertainty:.3f} "
        f"true={is_true}"
    )

all_true_in_candidates = 0
for c in candidates:
    if gen.is_true_pair(c.piece_a, c.piece_b):
        all_true_in_candidates += 1

print("\nTrue in top 20:", true_count)
print("True edge coverage in all candidates:", all_true_in_candidates, "/", len(gen.true_edges))