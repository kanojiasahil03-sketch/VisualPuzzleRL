from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable

import torch

STAGE7_ROOT = Path(__file__).resolve().parents[1]

TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"
RL_DIR = STAGE7_ROOT / "rl"

for path in (
    TRAINING_DIR,
    PERCEPTION_DIR,
    RL_DIR,
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from puzzle_dataset import PuzzleDataset
from candidate_edge_extractor import CandidateEdgeExtractor
from rollback_graph_env import RollbackGraphEnv

DATA_ROOT = STAGE7_ROOT / "data" / "coco_puzzles"

DEFAULT_CHECKPOINT = STAGE7_ROOT / "models" / "context_model_selected.pt"

RESULTS_ROOT = STAGE7_ROOT / "results" / "graph_baselines"


def adjacency_to_edge_set(
    adjacency: torch.Tensor,
    valid_piece_mask: torch.Tensor,
) -> set[tuple[int, int]]:
    adjacency = adjacency.bool()
    valid_piece_mask = valid_piece_mask.bool()

    number_of_slots = adjacency.shape[0]
    edges: set[tuple[int, int]] = set()

    for piece_i in range(number_of_slots):
        if not bool(valid_piece_mask[piece_i]):
            continue

        for piece_j in range(
            piece_i + 1,
            number_of_slots,
        ):
            if not bool(valid_piece_mask[piece_j]):
                continue

            if bool(adjacency[piece_i, piece_j]):
                edges.add((piece_i, piece_j))

    return edges


def run_policy(
    env: RollbackGraphEnv,
    choose_action: Callable[
        [RollbackGraphEnv, dict],
        int,
    ],
) -> dict[str, float | int]:
    _, info = env.reset()

    terminated = False
    truncated = False
    total_reward = 0.0

    while not terminated and not truncated:
        action = choose_action(env, info)

        (
            _,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        total_reward += reward

    return {
        "precision": float(info["precision"]),
        "recall": float(info["recall"]),
        "f1": float(info["f1"]),
        "tp": int(info["tp"]),
        "fp": int(info["fp"]),
        "fn": int(info["fn"]),
        "accepted_edges": int(info["accepted_edge_count"]),
        "total_reward": float(total_reward),
    }


def all_connect_policy(
    env: RollbackGraphEnv,
    info: dict,
) -> int:
    if info["candidate"] is None:
        return env.STOP

    return env.CONNECT


def make_threshold_policy(
    threshold: float,
) -> Callable[[RollbackGraphEnv, dict], int]:
    def threshold_policy(
        env: RollbackGraphEnv,
        info: dict,
    ) -> int:
        candidate = info["candidate"]

        if candidate is None:
            return env.STOP

        if candidate["probability"] >= threshold:
            return env.CONNECT

        return env.SKIP

    return threshold_policy


def make_random_policy(
    rng: random.Random,
    connect_probability: float = 0.5,
) -> Callable[[RollbackGraphEnv, dict], int]:
    def random_policy(
        env: RollbackGraphEnv,
        info: dict,
    ) -> int:
        if info["candidate"] is None:
            return env.STOP

        if rng.random() < connect_probability:
            return env.CONNECT

        return env.SKIP

    return random_policy


def oracle_candidate_policy(
    env: RollbackGraphEnv,
    info: dict,
) -> int:
    """
    Diagnostic upper bound.

    This policy uses true labels and is not a deployable policy.
    """
    candidate = info["candidate"]

    if candidate is None:
        return env.STOP

    edge = tuple(
        sorted(
            (
                int(candidate["piece_i"]),
                int(candidate["piece_j"]),
            )
        )
    )

    if edge in env.true_edges:
        return env.CONNECT

    return env.SKIP


def summarise(
    results: list[dict[str, float | int]],
) -> dict[str, float]:
    precisions = [float(result["precision"]) for result in results]

    recalls = [float(result["recall"]) for result in results]

    f1_values = [float(result["f1"]) for result in results]

    accepted_counts = [float(result["accepted_edges"]) for result in results]

    total_tp = sum(int(result["tp"]) for result in results)

    total_fp = sum(int(result["fp"]) for result in results)

    total_fn = sum(int(result["fn"]) for result in results)

    micro_precision = total_tp / max(
        total_tp + total_fp,
        1,
    )

    micro_recall = total_tp / max(
        total_tp + total_fn,
        1,
    )

    micro_f1 = (
        2.0
        * micro_precision
        * micro_recall
        / max(
            micro_precision + micro_recall,
            1e-12,
        )
    )

    return {
        "runs": len(results),
        "macro_precision": mean(precisions),
        "macro_recall": mean(recalls),
        "macro_f1": mean(f1_values),
        "f1_std": (pstdev(f1_values) if len(f1_values) > 1 else 0.0),
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "mean_accepted_edges": mean(accepted_counts),
    }


def print_summary(
    policy_name: str,
    summary: dict[str, float],
) -> None:
    print(
        f"{policy_name:<24}"
        f"{summary['macro_precision']:>11.4f}"
        f"{summary['macro_recall']:>11.4f}"
        f"{summary['macro_f1']:>11.4f}"
        f"{summary['f1_std']:>10.4f}"
        f"{summary['micro_f1']:>11.4f}"
        f"{summary['mean_accepted_edges']:>14.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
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
        "--threshold",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--random-runs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    dataset = PuzzleDataset(
        DATA_ROOT / args.split,
        image_size=128,
        shuffle_piece_order=False,
    )

    extractor = CandidateEdgeExtractor(
        checkpoint_path=args.checkpoint,
        top_k=args.top_k,
        device="cpu",
    )

    policy_results: dict[
        str,
        list[dict[str, float | int]],
    ] = {
        "all_connect": [],
        "threshold_greedy": [],
        "random": [],
        "oracle_candidate": [],
    }

    threshold_policy = make_threshold_policy(args.threshold)

    rng = random.Random(args.seed)

    print("=" * 92)
    print(f"{args.split.upper()} GRAPH-POLICY BASELINES")
    print("=" * 92)
    print(f"Puzzles: {len(dataset)}")
    print(f"Top-K: {args.top_k}")
    print(f"Greedy threshold: {args.threshold:.2f}")
    print(f"Random runs per puzzle: {args.random_runs}")
    print()

    for puzzle_index in range(len(dataset)):
        puzzle = dataset[puzzle_index]

        candidates = extractor.extract(
            pieces=puzzle["pieces"],
            valid_piece_mask=puzzle["valid_piece_mask"],
        )

        true_edges = adjacency_to_edge_set(
            adjacency=puzzle["adjacency"],
            valid_piece_mask=puzzle["valid_piece_mask"],
        )

        number_of_pieces = int(puzzle["valid_piece_mask"].sum().item())

        def make_env() -> RollbackGraphEnv:
            return RollbackGraphEnv(
                candidates=candidates,
                true_edges=true_edges,
                number_of_pieces=number_of_pieces,
                max_steps=args.top_k * 3,
            )

        policy_results["all_connect"].append(
            run_policy(
                make_env(),
                all_connect_policy,
            )
        )

        policy_results["threshold_greedy"].append(
            run_policy(
                make_env(),
                threshold_policy,
            )
        )

        policy_results["oracle_candidate"].append(
            run_policy(
                make_env(),
                oracle_candidate_policy,
            )
        )

        for _ in range(args.random_runs):
            policy_results["random"].append(
                run_policy(
                    make_env(),
                    make_random_policy(rng),
                )
            )

        if (puzzle_index + 1) % 10 == 0 or puzzle_index + 1 == len(dataset):
            print(f"Evaluated " f"{puzzle_index + 1}/{len(dataset)} puzzles")

    summaries = {name: summarise(results) for name, results in policy_results.items()}

    print()
    print("=" * 92)
    print("BASELINE RESULTS")
    print("=" * 92)

    print(
        f"{'Policy':<24}"
        f"{'Macro P':>11}"
        f"{'Macro R':>11}"
        f"{'Macro F1':>11}"
        f"{'F1 std':>10}"
        f"{'Micro F1':>11}"
        f"{'Accepted':>14}"
    )

    print("-" * 92)

    print_summary(
        "Random connect/skip",
        summaries["random"],
    )

    print_summary(
        "All top-K connect",
        summaries["all_connect"],
    )

    print_summary(
        f"Greedy threshold {args.threshold:.2f}",
        summaries["threshold_greedy"],
    )

    print_summary(
        "Oracle candidate ceiling",
        summaries["oracle_candidate"],
    )

    RESULTS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = RESULTS_ROOT / f"{args.split}_graph_baselines.json"

    output = {
        "split": args.split,
        "top_k": args.top_k,
        "threshold": args.threshold,
        "random_runs_per_puzzle": (args.random_runs),
        "checkpoint": str(args.checkpoint),
        "summaries": summaries,
    }

    output_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Saved results: {output_path}")


if __name__ == "__main__":
    main()
