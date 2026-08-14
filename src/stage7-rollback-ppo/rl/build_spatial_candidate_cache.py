from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch


STAGE7_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"

for directory in (TRAINING_DIR, PERCEPTION_DIR):
    directory_string = str(directory)

    if directory_string not in sys.path:
        sys.path.insert(0, directory_string)


from puzzle_dataset import PuzzleDataset
from spatial_candidate_edge_extractor import (
    SpatialCandidateEdgeExtractor,
)


DATA_ROOT = STAGE7_ROOT / "data" / "coco_puzzles"

DEFAULT_CHECKPOINT = (
    STAGE7_ROOT
    / "models"
    / "spatial_context_model_selected.pt"
)

DEFAULT_CACHE_ROOT = (
    STAGE7_ROOT
    / "data"
    / "spatial_candidate_cache"
)


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def extract_true_edges(
    adjacency: torch.Tensor,
    valid_piece_mask: torch.Tensor,
) -> list[dict[str, int]]:
    adjacency = adjacency.bool().cpu()
    valid_piece_mask = valid_piece_mask.bool().cpu()

    number_of_slots = adjacency.shape[0]

    upper_triangle = torch.triu(
        torch.ones(
            number_of_slots,
            number_of_slots,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    true_edge_mask = (
        adjacency
        & upper_triangle
        & valid_piece_mask[:, None]
        & valid_piece_mask[None, :]
    )

    indices = torch.nonzero(
        true_edge_mask,
        as_tuple=False,
    )

    return [
        {
            "piece_i": int(piece_i),
            "piece_j": int(piece_j),
        }
        for piece_i, piece_j in indices.tolist()
    ]


def validate_candidates(
    candidates: list[dict[str, int | float]],
    top_k: int,
) -> None:
    if len(candidates) != top_k:
        raise RuntimeError(
            f"Expected {top_k} candidates, "
            f"received {len(candidates)}."
        )

    pairs = [
        (
            int(candidate["piece_i"]),
            int(candidate["piece_j"]),
        )
        for candidate in candidates
    ]

    if len(pairs) != len(set(pairs)):
        raise RuntimeError(
            "Candidate list contains duplicate pairs."
        )

    if any(
        piece_i >= piece_j
        for piece_i, piece_j in pairs
    ):
        raise RuntimeError(
            "Each pair must satisfy piece_i < piece_j."
        )

    probabilities = [
        float(candidate["probability"])
        for candidate in candidates
    ]

    if probabilities != sorted(
        probabilities,
        reverse=True,
    ):
        raise RuntimeError(
            "Candidate probabilities are not sorted."
        )

    ranks = [
        int(candidate["rank"])
        for candidate in candidates
    ]

    if ranks != list(range(1, top_k + 1)):
        raise RuntimeError(
            "Candidate ranks must run from 1 to top_k."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build spatial candidate caches for rollback PPO."
        )
    )

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of puzzles for a smoke test.",
    )

    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    dataset = PuzzleDataset(
        DATA_ROOT / args.split,
        image_size=args.image_size,
        shuffle_piece_order=False,
    )

    number_of_puzzles = len(dataset)

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive.")

        number_of_puzzles = min(
            args.limit,
            number_of_puzzles,
        )

    if args.output is not None:
        output_path = args.output
    elif args.limit is None:
        output_path = (
            DEFAULT_CACHE_ROOT
            / f"{args.split}_top{args.top_k}.json"
        )
    else:
        output_path = (
            DEFAULT_CACHE_ROOT
            / (
                f"{args.split}_top{args.top_k}"
                f"_limit{number_of_puzzles}.json"
            )
        )

    extractor = SpatialCandidateEdgeExtractor(
        checkpoint_path=args.checkpoint,
        top_k=args.top_k,
        device=args.device,
    )

    puzzle_records: list[dict] = []

    for puzzle_index in range(number_of_puzzles):
        item = dataset[puzzle_index]

        valid_piece_mask = (
            item["valid_piece_mask"].bool()
        )

        candidate_objects = extractor.extract(
            pieces=item["pieces"],
            valid_piece_mask=valid_piece_mask,
        )

        candidates = [
            candidate.to_dict()
            for candidate in candidate_objects
        ]

        validate_candidates(
            candidates=candidates,
            top_k=args.top_k,
        )

        true_edges = extract_true_edges(
            adjacency=item["adjacency"],
            valid_piece_mask=valid_piece_mask,
        )

        puzzle_records.append(
            {
                "puzzle_index": puzzle_index,
                "number_of_slots": int(
                    item["pieces"].shape[0]
                ),
                "number_of_valid_pieces": int(
                    valid_piece_mask.sum().item()
                ),
                "candidates": candidates,
                "true_edges": true_edges,
            }
        )

        completed = puzzle_index + 1

        if (
            completed % 25 == 0
            or completed == number_of_puzzles
        ):
            print(
                f"Processed "
                f"{completed}/{number_of_puzzles} puzzles"
            )

    cache = {
        "schema_version": 1,
        "split": args.split,
        "checkpoint": str(
            args.checkpoint.resolve()
        ),
        "checkpoint_sha256": checkpoint_sha256(
            args.checkpoint
        ),
        "top_k": args.top_k,
        "image_size": args.image_size,
        "shuffle_piece_order": False,
        "ground_truth_usage": (
            "reward_and_evaluation_only"
        ),
        "number_of_puzzles": number_of_puzzles,
        "puzzles": puzzle_records,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(cache, indent=2),
        encoding="utf-8",
    )

    temporary_path.replace(output_path)

    print()
    print(f"Saved cache: {output_path}")
    print(f"Puzzles: {number_of_puzzles}")
    print(f"Candidates per puzzle: {args.top_k}")


if __name__ == "__main__":
    main()
