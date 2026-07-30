import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from puzzle_env_combined import CutPuzzleEnv
from visual_context_model import preprocess_piece


def inspect(puzzle_dir: str, top_n: int) -> None:
    env = CutPuzzleEnv(
        puzzle_dir=puzzle_dir,
        top_k=66,
        max_steps=90,
        seed=123,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",
    )

    # Generates candidates and combined probabilities.
    env.reset()

    pieces = sorted(
        env.generator.pieces,
        key=lambda piece: piece.piece_id,
    )

    piece_tensors = [
        preprocess_piece(
            piece.piece_image_path,
            piece.mask_path,
        )
        for piece in pieces
    ]

    batch = torch.stack(piece_tensors)

    with torch.no_grad():
        embeddings = env.visual_model.encode_pieces(batch)
        global_context = env.visual_model.compute_global_context(embeddings)

    embeddings_np = embeddings.detach().cpu().numpy()
    context_np = global_context.detach().cpu().numpy().reshape(-1)

    print("\n===== Puzzle information =====")
    print("Puzzle:", puzzle_dir)
    print("Number of pieces:", len(pieces))
    print("Piece embedding shape:", embeddings_np.shape)
    print("Global context shape:", context_np.shape)

    print("\n===== Global context summary =====")
    print("Mean:", float(context_np.mean()))
    print("Std:", float(context_np.std()))
    print("Min:", float(context_np.min()))
    print("Max:", float(context_np.max()))
    print("L2 norm:", float(np.linalg.norm(context_np)))

    # Printing a few dimensions is useful for checking NaN/constant collapse,
    # but these values have no direct semantic names.
    print(
        "First 16 context values:",
        np.round(context_np[:16], 4).tolist(),
    )

    print("\n===== Piece embedding summaries =====")

    for piece, embedding in zip(pieces, embeddings_np):
        print(
            f"piece_{piece.piece_id:03d}: "
            f"mean={embedding.mean():.4f}, "
            f"std={embedding.std():.4f}, "
            f"norm={np.linalg.norm(embedding):.4f}, "
            f"min={embedding.min():.4f}, "
            f"max={embedding.max():.4f}"
        )

    embedding_by_id = {
        piece.piece_id: embeddings[index] for index, piece in enumerate(pieces)
    }

    ranked = []

    with torch.no_grad():
        for index, candidate in enumerate(env.current_candidates):
            piece_a = candidate.piece_a
            piece_b = candidate.piece_b

            visual_probability = env.visual_model.predict_single(
                embedding_by_id[piece_a],
                embedding_by_id[piece_b],
                global_context,
            )

            combined_probability = float(env.combined_probabilities[index])

            is_true = env.generator.is_true_pair(
                piece_a,
                piece_b,
            )

            ranked.append(
                {
                    "piece_a": piece_a,
                    "piece_b": piece_b,
                    "visual_probability": float(visual_probability),
                    "handcrafted_score": float(candidate.final_score),
                    "combined_probability": combined_probability,
                    "is_true": bool(is_true),
                }
            )

    ranked.sort(
        key=lambda item: item["combined_probability"],
        reverse=True,
    )

    print(f"\n===== Top {top_n} predicted neighbour pairs =====")

    for rank, item in enumerate(ranked[:top_n], start=1):
        label = "TRUE" if item["is_true"] else "FALSE"

        print(
            f"{rank:02d}. "
            f"piece_{item['piece_a']:03d} ↔ "
            f"piece_{item['piece_b']:03d} | "
            f"visual={item['visual_probability']:.4f} | "
            f"combined={item['combined_probability']:.4f} | "
            f"handcrafted={item['handcrafted_score']:.4f} | "
            f"label={label}"
        )

    true_ranks = [rank for rank, item in enumerate(ranked, start=1) if item["is_true"]]

    false_in_top = sum(not item["is_true"] for item in ranked[:top_n])

    print("\n===== Ranking diagnostic =====")
    print("True edges:", len(true_ranks))
    print("Best true-edge rank:", min(true_ranks) if true_ranks else None)
    print("Worst true-edge rank:", max(true_ranks) if true_ranks else None)
    print(
        f"False pairs in top {top_n}:",
        false_in_top,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect CNN piece embeddings and compatibility ranking."
    )

    parser.add_argument(
        "--puzzle-dir",
        default="data/ppo_puzzles/test/puzzle_000",
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    inspect(args.puzzle_dir, args.top_n)
