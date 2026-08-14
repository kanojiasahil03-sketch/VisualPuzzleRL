from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

TRAINING_DIR = ROOT / "training"
PERCEPTION_DIR = ROOT / "perception"

for directory in (TRAINING_DIR, PERCEPTION_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from puzzle_dataset import PuzzleDataset
from spatial_candidate_edge_extractor import SpatialCandidateEdgeExtractor


CHECKPOINT = (
    ROOT
    / "models"
    / "spatial_context_model_selected.pt"
)

UNSEEN_ROOT = (
    ROOT
    / "data"
    / "unseen_test"
)

OUTPUT = (
    ROOT
    / "data"
    / "spatial_candidate_cache"
    / "unseen_top50.json"
)

IMAGE_SIZE = 128
TOP_K = 50


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def load_puzzle(puzzle_dir: Path):
    with open(
        puzzle_dir / "metadata.json",
        encoding="utf-8",
    ) as f:
        metadata = json.load(f)

    # SAME ordering as PuzzleDataset
    pieces_metadata = sorted(
        metadata["pieces"],
        key=lambda item: int(item["piece_id"]),
    )

    # Use the SAME piece loader from training.
    loader = PuzzleDataset.__new__(PuzzleDataset)
    loader.image_size = IMAGE_SIZE

    tensors = []

    for piece in pieces_metadata:
        piece_path = (
            puzzle_dir
            / piece["piece_image_path"]
        )

        tensors.append(
            loader._load_piece(piece_path)
        )

    pieces = torch.stack(tensors)

    valid_piece_mask = torch.ones(
        pieces.shape[0],
        dtype=torch.bool,
    )

    return (
        metadata,
        pieces,
        valid_piece_mask,
    )


def true_edges_for_evaluation(metadata):
    """
    Ground truth is stored ONLY so we can evaluate
    after inference.

    It is never passed to the perception model or PPO.
    """
    edges = []

    for edge in metadata["true_edges"]:
        a = int(edge[0])
        b = int(edge[1])

        if a > b:
            a, b = b, a

        edges.append(
            {
                "piece_i": a,
                "piece_j": b,
            }
        )

    return edges


def main():

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    puzzle_dirs = [
        UNSEEN_ROOT / "image_01" / "puzzle",
        UNSEEN_ROOT / "image_02" / "puzzle",
    ]

    for path in puzzle_dirs:
        if not path.exists():
            raise FileNotFoundError(path)

    print("=" * 76)
    print("UNSEEN PUZZLE SPATIAL CANDIDATE EXTRACTION")
    print("=" * 76)

    print("Checkpoint:")
    print(CHECKPOINT)

    print()
    print("Checkpoint SHA256:")
    print(sha256(CHECKPOINT))

    print()

    extractor = SpatialCandidateEdgeExtractor(
        checkpoint_path=CHECKPOINT,
        top_k=TOP_K,
        device="cpu",
    )

    records = []

    for puzzle_index, puzzle_dir in enumerate(
        puzzle_dirs
    ):

        (
            metadata,
            pieces,
            valid_mask,
        ) = load_puzzle(puzzle_dir)

        print("-" * 76)
        print(
            f"Puzzle {puzzle_index}: "
            f"{puzzle_dir.parent.name}"
        )

        print(
            "Pieces:",
            pieces.shape,
        )

        # FROZEN spatial model inference
        candidates_obj = extractor.extract(
            pieces=pieces,
            valid_piece_mask=valid_mask,
        )

        candidates = [
            candidate.to_dict()
            for candidate in candidates_obj
        ]

        print(
            "Candidates:",
            len(candidates),
        )

        print("Top 5:")

        for c in candidates[:5]:
            print(
                f"  "
                f"{c['piece_i']}-{c['piece_j']}  "
                f"p={c['probability']:.4f}  "
                f"rank={c['rank']}"
            )

        records.append(
            {
                "puzzle_index": puzzle_index,
                "puzzle_name": puzzle_dir.parent.name,
                "number_of_slots": int(
                    pieces.shape[0]
                ),
                "number_of_valid_pieces": int(
                    valid_mask.sum().item()
                ),
                "candidates": candidates,

                # Evaluation only
                "true_edges": (
                    true_edges_for_evaluation(
                        metadata
                    )
                ),
            }
        )

    cache = {
        "schema_version": 1,
        "split": "unseen",
        "checkpoint": str(
            CHECKPOINT.resolve()
        ),
        "checkpoint_sha256": sha256(
            CHECKPOINT
        ),
        "top_k": TOP_K,
        "image_size": IMAGE_SIZE,
        "shuffle_piece_order": False,
        "ground_truth_usage": (
            "reward_and_evaluation_only"
        ),
        "number_of_puzzles": len(records),
        "puzzles": records,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(
            cache,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 76)
    print("DONE")
    print("=" * 76)
    print("Saved:", OUTPUT)
    print("Puzzles:", len(records))
    print("Candidates/puzzle:", TOP_K)


if __name__ == "__main__":
    main()
