import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from puzzle_env_combined import CutPuzzleEnv

FEATURE_NAMES = [
    "no_bbox_final_score",
    "combined_probability",
    "uncertainty",
    "boundary_score",
    "colour_score",
    "texture_score",
    "context_score",
    "geometry_score",
    "valid",
    "degree_a",
    "degree_b",
    "same_component",
    "wrong_ratio",
]

def main():
    env = CutPuzzleEnv(
        puzzle_dir="data/ppo_puzzles/train/puzzle_000",
        top_k=66,
        max_steps=90,
        seed=42,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",
    )
    obs = env.reset()
    graph_features = np.asarray(env.graph.graph_features(), dtype=np.float32)
    candidate_obs = obs[len(graph_features):].reshape(
        len(env.current_candidates), len(FEATURE_NAMES),
    )
    print("Observation shape:", obs.shape)
    print("Graph feature count:", len(graph_features))
    print("Candidate matrix shape:", candidate_obs.shape)
    print("Candidates:", len(env.current_candidates))
    print()
    probs = env.combined_probabilities
    print("Combined probabilities descending:", bool(np.all(probs[:-1] >= probs[1:])))
    print("Observation probabilities aligned:", bool(np.allclose(candidate_obs[:, 1], probs, atol=1e-7)))
    print("Finite observation:", bool(np.isfinite(obs).all()))
    print("NaN count:", int(np.isnan(obs).sum()))
    print("Inf count:", int(np.isinf(obs).sum()))
    print("Observation min/max:", float(obs.min()), float(obs.max()))
    print("\nTop 10 candidate rows:")
    for index in range(10):
        candidate = env.current_candidates[index]
        row = candidate_obs[index]
        print(f"{index:2d}: pair=({candidate.piece_a},{candidate.piece_b}) "
              f"true={env.generator.is_true_pair(candidate.piece_a, candidate.piece_b)} "
              f"combined={row[1]:.6f} no_bbox={row[0]:.6f} "
              f"uncertainty={row[2]:.6f} valid={row[8]:.0f}")
    print("\nFeature ranges:")
    for feature_index, name in enumerate(FEATURE_NAMES):
        values = candidate_obs[:, feature_index]
        print(f"{name:24s} min={values.min():.6f} max={values.max():.6f} mean={values.mean():.6f}")

if __name__ == "__main__":
    main()
