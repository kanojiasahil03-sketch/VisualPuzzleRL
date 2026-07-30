import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from puzzle_env_combined import CutPuzzleEnv
from visual_context_model import preprocess_piece


def load_embeddings(env):
    pieces = sorted(
        env.generator.pieces,
        key=lambda piece: piece.piece_id,
    )

    tensors = [
        preprocess_piece(
            piece.piece_image_path,
            piece.mask_path,
        )
        for piece in pieces
    ]

    batch = torch.stack(tensors)

    with torch.no_grad():
        embeddings = env.visual_model.encode_pieces(batch)
        context = env.visual_model.compute_global_context(embeddings)

    embedding_by_id = {
        piece.piece_id: embeddings[index]
        for index, piece in enumerate(pieces)
    }

    return pieces, embeddings, context, embedding_by_id


def inspect(
    puzzle_dir: str,
    shuffled_puzzle_dir: str,
    top_n: int,
) -> None:
    env = CutPuzzleEnv(
        puzzle_dir=puzzle_dir,
        top_k=66,
        max_steps=90,
        seed=123,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",
    )
    env.reset()

    other_env = CutPuzzleEnv(
        puzzle_dir=shuffled_puzzle_dir,
        top_k=66,
        max_steps=90,
        seed=456,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",
    )
    other_env.reset()

    _, embeddings, normal_context, embedding_by_id = load_embeddings(env)
    _, _, shuffled_context, _ = load_embeddings(other_env)

    zero_context = torch.zeros_like(normal_context)

    rows = []

    with torch.no_grad():
        for candidate in env.current_candidates:
            piece_a = candidate.piece_a
            piece_b = candidate.piece_b

            emb_a = embedding_by_id[piece_a]
            emb_b = embedding_by_id[piece_b]

            normal_probability = float(
                env.visual_model.predict_single(
                    emb_a,
                    emb_b,
                    normal_context,
                )
            )

            zero_probability = float(
                env.visual_model.predict_single(
                    emb_a,
                    emb_b,
                    zero_context,
                )
            )

            shuffled_probability = float(
                env.visual_model.predict_single(
                    emb_a,
                    emb_b,
                    shuffled_context,
                )
            )

            is_true = env.generator.is_true_pair(
                piece_a,
                piece_b,
            )

            rows.append(
                {
                    "piece_a": piece_a,
                    "piece_b": piece_b,
                    "is_true": bool(is_true),
                    "normal": normal_probability,
                    "zero": zero_probability,
                    "shuffled": shuffled_probability,
                    "delta_zero": abs(
                        normal_probability - zero_probability
                    ),
                    "delta_shuffled": abs(
                        normal_probability - shuffled_probability
                    ),
                }
            )

    rows.sort(
        key=lambda row: row["normal"],
        reverse=True,
    )

    mean_delta_zero = float(
        np.mean([row["delta_zero"] for row in rows])
    )
    max_delta_zero = float(
        np.max([row["delta_zero"] for row in rows])
    )

    mean_delta_shuffled = float(
        np.mean([row["delta_shuffled"] for row in rows])
    )
    max_delta_shuffled = float(
        np.max([row["delta_shuffled"] for row in rows])
    )

    true_rows = [row for row in rows if row["is_true"]]
    false_rows = [row for row in rows if not row["is_true"]]

    print("\n===== Context ablation =====")
    print("Main puzzle:", puzzle_dir)
    print("Shuffled-context puzzle:", shuffled_puzzle_dir)
    print("Candidates:", len(rows))
    print("Embedding shape:", tuple(embeddings.shape))

    print("\n===== Aggregate context effect =====")
    print(f"Mean |normal - zero|: {mean_delta_zero:.6f}")
    print(f"Max  |normal - zero|: {max_delta_zero:.6f}")
    print(
        f"Mean |normal - shuffled|: "
        f"{mean_delta_shuffled:.6f}"
    )
    print(
        f"Max  |normal - shuffled|: "
        f"{max_delta_shuffled:.6f}"
    )

    print("\n===== Mean probability by label =====")
    print(
        "TRUE normal:",
        float(np.mean([row["normal"] for row in true_rows])),
    )
    print(
        "TRUE zero:",
        float(np.mean([row["zero"] for row in true_rows])),
    )
    print(
        "TRUE shuffled:",
        float(np.mean([row["shuffled"] for row in true_rows])),
    )
    print(
        "FALSE normal:",
        float(np.mean([row["normal"] for row in false_rows])),
    )
    print(
        "FALSE zero:",
        float(np.mean([row["zero"] for row in false_rows])),
    )
    print(
        "FALSE shuffled:",
        float(np.mean([row["shuffled"] for row in false_rows])),
    )

    print(f"\n===== Top {top_n} pairs by normal context =====")

    for rank, row in enumerate(rows[:top_n], start=1):
        label = "TRUE" if row["is_true"] else "FALSE"

        print(
            f"{rank:02d}. "
            f"piece_{row['piece_a']:03d} ↔ "
            f"piece_{row['piece_b']:03d} | "
            f"normal={row['normal']:.4f} | "
            f"zero={row['zero']:.4f} | "
            f"shuffled={row['shuffled']:.4f} | "
            f"Δzero={row['delta_zero']:.4f} | "
            f"Δshuffled={row['delta_shuffled']:.4f} | "
            f"label={label}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Measure whether the visual model uses global puzzle context."
        )
    )

    parser.add_argument(
        "--puzzle-dir",
        default="data/ppo_puzzles/test/puzzle_000",
    )

    parser.add_argument(
        "--shuffled-puzzle-dir",
        default="data/ppo_puzzles/test/puzzle_001",
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    inspect(
        puzzle_dir=args.puzzle_dir,
        shuffled_puzzle_dir=args.shuffled_puzzle_dir,
        top_n=args.top_n,
    )
