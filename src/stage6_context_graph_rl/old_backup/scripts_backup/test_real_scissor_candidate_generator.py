import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from real_scissor_candidate_generator import RealScissorCandidateGenerator


gen = RealScissorCandidateGenerator(
    puzzle_dir="data/ppo_puzzles/puzzle_001",
    top_k=40,
    seed=42
)

candidates = gen.generate_candidates(num_false_candidates=60)
top = gen.top_k_candidates(candidates)

print("Pieces:", len(gen.pieces))
print("True edges:", len(gen.true_edges))
print("Total candidates:", len(candidates))
print("Top candidates:", len(top))

true_in_top = 0

print("\nTop candidates:")
for c in top:
    is_true = gen.is_true_pair(c.piece_a, c.piece_b)
    if is_true:
        true_in_top += 1

    print(
        f"id={c.candidate_id:03d} "
        f"{c.piece_a}-{c.piece_b} "
        f"score={c.final_score:.3f} "
        f"uncertainty={c.uncertainty:.3f} "
        f"true={is_true}"
    )

print("\nTrue candidates in top_k:", true_in_top, "/", len(top))
print("Recall-like top_k true edge coverage:", true_in_top, "/", len(gen.true_edges))