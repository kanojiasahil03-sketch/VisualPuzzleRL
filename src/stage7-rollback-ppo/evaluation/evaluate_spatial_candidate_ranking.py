from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

import torch

STAGE7_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = STAGE7_ROOT / "training"
PERCEPTION_DIR = STAGE7_ROOT / "perception"

for path in (TRAINING_DIR, PERCEPTION_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from puzzle_dataset import PuzzleDataset
from piece_context_spatial_encoder import FullSpatialContextModel

DATA_ROOT = STAGE7_ROOT / "data" / "coco_puzzles"

DEFAULT_CHECKPOINT = STAGE7_ROOT / "models" / "spatial_context_model_selected.pt"

RESULTS_ROOT = STAGE7_ROOT / "results" / "spatial_candidate_ranking"

DEFAULT_K_VALUES = [
    10,
    15,
    20,
    25,
    30,
    35,
    40,
    45,
    50,
    55,
    60,
    66,
]


def calculate_auc(
    scores: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """
    Pairwise ROC-AUC without requiring sklearn.
    """
    positive_scores = scores[labels]
    negative_scores = scores[~labels]

    if positive_scores.numel() == 0 or negative_scores.numel() == 0:
        return float("nan")

    comparisons = (
        positive_scores[:, None] > negative_scores[None, :]
    ).float() + 0.5 * (positive_scores[:, None] == negative_scores[None, :]).float()

    return float(comparisons.mean().item())


def graph_statistics(
    ranked_pairs: list[tuple[int, int]],
    number_of_pieces: int,
    k: int,
) -> dict[str, float | int | bool]:
    """
    Measure connectivity of the graph formed by the top-K pairs.
    """
    parent = list(range(number_of_pieces))
    component_size = [1] * number_of_pieces
    degree = [0] * number_of_pieces

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]

        return node

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)

        if first_root == second_root:
            return

        if component_size[first_root] < component_size[second_root]:
            first_root, second_root = second_root, first_root

        parent[second_root] = first_root
        component_size[first_root] += component_size[second_root]

    selected_pairs = ranked_pairs[: min(k, len(ranked_pairs))]

    for first, second in selected_pairs:
        degree[first] += 1
        degree[second] += 1
        union(first, second)

    roots = [find(node) for node in range(number_of_pieces)]
    unique_roots = set(roots)

    sizes: dict[int, int] = {}

    for root in roots:
        sizes[root] = sizes.get(root, 0) + 1

    largest_component = max(sizes.values())
    isolated_pieces = sum(value == 0 for value in degree)

    return {
        "connected": len(unique_roots) == 1,
        "components": len(unique_roots),
        "isolated_pieces": isolated_pieces,
        "largest_component_fraction": (largest_component / number_of_pieces),
    }


def evaluate_puzzle(
    model: FullSpatialContextModel,
    dataset: PuzzleDataset,
    puzzle_index: int,
    device: torch.device,
    k_values: list[int],
) -> dict:
    item = dataset[puzzle_index]

    pieces = item["pieces"].unsqueeze(0).to(device)

    valid_piece_mask = item["valid_piece_mask"].bool().unsqueeze(0).to(device)

    adjacency = item["adjacency"].bool().to(device)

    with torch.no_grad():
        output = model(
            pieces,
            valid_piece_mask=valid_piece_mask,
        )

        probability_matrix = torch.sigmoid(output.adjacency_logits[0])

    valid_mask = valid_piece_mask[0]
    number_of_slots = int(valid_mask.shape[0])

    upper_triangle = torch.triu(
        torch.ones(
            number_of_slots,
            number_of_slots,
            dtype=torch.bool,
            device=device,
        ),
        diagonal=1,
    )

    pair_mask = valid_mask[:, None] & valid_mask[None, :] & upper_triangle

    pair_indices = torch.nonzero(
        pair_mask,
        as_tuple=False,
    )

    pair_scores = probability_matrix[pair_mask]
    pair_labels = adjacency[pair_mask]

    ranking = torch.argsort(
        pair_scores,
        descending=True,
    )

    ranked_scores = pair_scores[ranking]
    ranked_labels = pair_labels[ranking]
    ranked_indices = pair_indices[ranking]

    number_of_pairs = int(ranked_labels.numel())
    number_of_true_edges = int(ranked_labels.sum().item())

    if number_of_true_edges == 0:
        raise RuntimeError(f"Puzzle {puzzle_index} contains no true edges")

    cumulative_true = torch.cumsum(
        ranked_labels.float(),
        dim=0,
    )

    ranks = torch.arange(
        1,
        number_of_pairs + 1,
        dtype=torch.float32,
        device=device,
    )

    prefix_precision = cumulative_true / ranks
    prefix_recall = cumulative_true / number_of_true_edges

    prefix_f1 = (
        2.0
        * prefix_precision
        * prefix_recall
        / (prefix_precision + prefix_recall).clamp_min(1e-12)
    )

    best_prefix_f1 = float(prefix_f1.max().item())

    average_precision = float(
        (prefix_precision * ranked_labels.float()).sum().item() / number_of_true_edges
    )

    true_edge_positions = torch.nonzero(
        ranked_labels,
        as_tuple=False,
    ).flatten()

    first_true_edge_rank = int(true_edge_positions.min().item() + 1)

    last_true_edge_rank = int(true_edge_positions.max().item() + 1)

    false_before_last = last_true_edge_rank - number_of_true_edges

    reciprocal_rank = 1.0 / first_true_edge_rank

    valid_indices = (
        torch.nonzero(
            valid_mask,
            as_tuple=False,
        )
        .flatten()
        .tolist()
    )

    index_mapping = {
        original_index: local_index
        for local_index, original_index in enumerate(valid_indices)
    }

    ranked_pairs = []

    for first, second in ranked_indices.cpu().tolist():
        ranked_pairs.append(
            (
                index_mapping[first],
                index_mapping[second],
            )
        )

    per_k = {}

    for k in k_values:
        effective_k = min(k, number_of_pairs)

        true_in_top_k = int(ranked_labels[:effective_k].sum().item())

        recall_at_k = true_in_top_k / number_of_true_edges

        precision_at_k = true_in_top_k / effective_k

        graph_result = graph_statistics(
            ranked_pairs=ranked_pairs,
            number_of_pieces=len(valid_indices),
            k=effective_k,
        )

        per_k[str(k)] = {
            "effective_k": effective_k,
            "true_edges": true_in_top_k,
            "recall": recall_at_k,
            "precision": precision_at_k,
            **graph_result,
        }

    return {
        "puzzle_index": puzzle_index,
        "number_of_pairs": number_of_pairs,
        "number_of_true_edges": number_of_true_edges,
        "average_precision": average_precision,
        "roc_auc": calculate_auc(
            pair_scores,
            pair_labels,
        ),
        "best_prefix_f1": best_prefix_f1,
        "first_true_edge_rank": first_true_edge_rank,
        "last_true_edge_rank": last_true_edge_rank,
        "false_before_last": false_before_last,
        "reciprocal_rank": reciprocal_rank,
        "per_k": per_k,
    }


def average(values: list[float]) -> float:
    return float(mean(values))


def standard_deviation(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0

    return float(pstdev(values))


def print_overall_summary(
    puzzle_results: list[dict],
) -> dict:
    true_edges = [float(result["number_of_true_edges"]) for result in puzzle_results]

    average_precisions = [
        float(result["average_precision"]) for result in puzzle_results
    ]

    auc_values = [float(result["roc_auc"]) for result in puzzle_results]

    best_prefix_values = [float(result["best_prefix_f1"]) for result in puzzle_results]

    last_ranks = [float(result["last_true_edge_rank"]) for result in puzzle_results]

    false_before_last_values = [
        float(result["false_before_last"]) for result in puzzle_results
    ]

    reciprocal_ranks = [float(result["reciprocal_rank"]) for result in puzzle_results]

    summary = {
        "mean_true_edges": average(true_edges),
        "mean_average_precision": average(average_precisions),
        "std_average_precision": standard_deviation(average_precisions),
        "mean_roc_auc": average(auc_values),
        "std_roc_auc": standard_deviation(auc_values),
        "mean_best_prefix_f1": average(best_prefix_values),
        "mean_last_true_edge_rank": average(last_ranks),
        "mean_false_before_last": average(false_before_last_values),
        "mean_reciprocal_rank": average(reciprocal_ranks),
    }

    print()
    print("=" * 88)
    print("PER-PUZZLE RANKING SUMMARY")
    print("=" * 88)

    print(f"Mean true edges per puzzle:       " f"{summary['mean_true_edges']:.2f}")

    print(
        f"Mean average precision:           "
        f"{summary['mean_average_precision']:.4f} "
        f"± {summary['std_average_precision']:.4f}"
    )

    print(
        f"Mean per-puzzle ROC-AUC:          "
        f"{summary['mean_roc_auc']:.4f} "
        f"± {summary['std_roc_auc']:.4f}"
    )

    print(f"Mean best-prefix F1:              " f"{summary['mean_best_prefix_f1']:.4f}")

    print(
        f"Mean final true-edge rank:        "
        f"{summary['mean_last_true_edge_rank']:.2f}"
    )

    print(
        f"Mean false pairs before final "
        f"true edge: {summary['mean_false_before_last']:.2f}"
    )

    print(
        f"Mean reciprocal rank:             " f"{summary['mean_reciprocal_rank']:.4f}"
    )

    return summary


def print_k_summary(
    puzzle_results: list[dict],
    k_values: list[int],
) -> dict[str, dict]:
    print()
    print("=" * 88)
    print("TOP-K CANDIDATE QUALITY")
    print("=" * 88)

    print(
        f"{'K':>4} "
        f"{'Recall@K':>10} "
        f"{'Precision@K':>12} "
        f"{'Puzzles≥90%':>12} "
        f"{'Connected':>10} "
        f"{'Avg isolated':>13} "
        f"{'Largest comp.':>13}"
    )

    print("-" * 88)

    summary = {}

    for k in k_values:
        key = str(k)

        recalls = [float(result["per_k"][key]["recall"]) for result in puzzle_results]

        precisions = [
            float(result["per_k"][key]["precision"]) for result in puzzle_results
        ]

        recall_90_rate = average([1.0 if value >= 0.90 else 0.0 for value in recalls])

        connected_rate = average(
            [
                1.0 if result["per_k"][key]["connected"] else 0.0
                for result in puzzle_results
            ]
        )

        isolated_values = [
            float(result["per_k"][key]["isolated_pieces"]) for result in puzzle_results
        ]

        largest_component_values = [
            float(result["per_k"][key]["largest_component_fraction"])
            for result in puzzle_results
        ]

        k_summary = {
            "mean_recall": average(recalls),
            "mean_precision": average(precisions),
            "puzzles_recall_at_least_90": recall_90_rate,
            "connected_rate": connected_rate,
            "mean_isolated_pieces": average(isolated_values),
            "mean_largest_component_fraction": average(largest_component_values),
        }

        summary[key] = k_summary

        print(
            f"{k:>4} "
            f"{k_summary['mean_recall']:>10.4f} "
            f"{k_summary['mean_precision']:>12.4f} "
            f"{k_summary['puzzles_recall_at_least_90']:>11.1%} "
            f"{k_summary['connected_rate']:>9.1%} "
            f"{k_summary['mean_isolated_pieces']:>13.2f} "
            f"{k_summary['mean_largest_component_fraction']:>13.4f}"
        )

    return summary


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
        "--fixed-k",
        type=int,
        default=None,
        help=(
            "Required when evaluating the test split. "
            "Select this value using validation only."
        ),
    )

    args = parser.parse_args()

    if args.split == "test" and args.fixed_k is None:
        raise ValueError(
            "Test ranking evaluation requires --fixed-k. "
            "Choose K using validation first."
        )

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    if args.split == "validation":
        k_values = DEFAULT_K_VALUES
    else:
        assert args.fixed_k is not None
        k_values = [args.fixed_k]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PuzzleDataset(
        DATA_ROOT / args.split,
        image_size=128,
        shuffle_piece_order=False,
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    model = FullSpatialContextModel(
        input_channels=checkpoint.get(
            "input_channels",
            4,
        ),
        embedding_dim=checkpoint.get(
            "embedding_dim",
            256,
        ),
        spatial_projection_dim=checkpoint.get(
            "spatial_projection_dim",
            32,
        ),
        spatial_interaction_dim=checkpoint.get(
            "spatial_interaction_dim",
            128,
        ),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    print("=" * 88)
    print(f"{args.split.upper()} SPATIAL CANDIDATE-RANKING EVALUATION")
    print("=" * 88)
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Puzzles: {len(dataset)}")

    puzzle_results = []

    for puzzle_index in range(len(dataset)):
        result = evaluate_puzzle(
            model=model,
            dataset=dataset,
            puzzle_index=puzzle_index,
            device=device,
            k_values=k_values,
        )

        puzzle_results.append(result)

        if (puzzle_index + 1) % 10 == 0 or puzzle_index + 1 == len(dataset):
            print(f"Evaluated " f"{puzzle_index + 1}/{len(dataset)} puzzles")

    overall_summary = print_overall_summary(puzzle_results)

    k_summary = print_k_summary(
        puzzle_results,
        k_values,
    )

    RESULTS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = RESULTS_ROOT / f"{args.split}_candidate_ranking.json"

    output = {
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "number_of_puzzles": len(dataset),
        "overall": overall_summary,
        "top_k": k_summary,
        "per_puzzle": puzzle_results,
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=2,
        )

    print()
    print(f"Saved results: {output_path}")


if __name__ == "__main__":
    main()
