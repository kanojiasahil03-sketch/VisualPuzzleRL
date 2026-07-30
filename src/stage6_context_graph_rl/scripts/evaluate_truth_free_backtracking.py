import argparse
import copy
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graph_memory import CandidateConnection, GraphMemory
from multi_puzzle_env_combined import MultiPuzzleGymEnv


@dataclass
class SearchResult:
    selected: List[CandidateConnection]
    score: float
    nodes_explored: int


class BoundedBacktrackingSolver:
    """
    Truth-free bounded backtracking over tentative graph states.

    Ground-truth adjacency is never accessed by this class.
    """

    def __init__(
        self,
        num_pieces: int,
        branch_width: int = 4,
        max_degree: int = 7,
        min_probability: float = 0.01,
        max_search_nodes: int = 25000,
    ):
        self.num_pieces = num_pieces
        self.branch_width = branch_width
        self.max_degree = max_degree
        self.min_probability = min_probability
        self.max_search_nodes = max_search_nodes

        # First prototype constructs a spanning tree.
        self.target_edges = max(num_pieces - 1, 0)

        self.best_selected: Optional[List[CandidateConnection]] = None
        self.best_score = float("-inf")
        self.nodes_explored = 0

    def _candidate_valid(
        self,
        graph: GraphMemory,
        candidate: CandidateConnection,
    ) -> bool:
        if not graph.is_physically_valid(candidate):
            return False

        if graph.degree(candidate.piece_a) >= self.max_degree:
            return False

        if graph.degree(candidate.piece_b) >= self.max_degree:
            return False

        # Spanning-tree prototype:
        # do not create cycles during the first truth-free implementation.
        if graph.same_component(candidate.piece_a, candidate.piece_b):
            return False

        probability = float(candidate.final_score)

        if probability < self.min_probability:
            return False

        return True

    @staticmethod
    def _edge_log_score(
        candidate: CandidateConnection,
    ) -> float:
        probability = min(
            max(float(candidate.final_score), 1e-8),
            1.0,
        )

        return math.log(probability)

    def _remaining_connection_possible(
        self,
        graph: GraphMemory,
        selected_count: int,
    ) -> bool:
        """
        Check whether the remaining edge budget could still connect
        all current components.
        """
        components = graph.component_count()
        edges_remaining = self.target_edges - selected_count

        # Connecting C components requires at least C - 1 new edges.
        return edges_remaining >= components - 1

    def _search(
        self,
        graph: GraphMemory,
        candidates: List[CandidateConnection],
        selected: List[CandidateConnection],
        used_ids: Set[int],
        score: float,
    ) -> None:
        if self.nodes_explored >= self.max_search_nodes:
            return

        self.nodes_explored += 1

        selected_count = len(selected)

        if selected_count == self.target_edges:
            if graph.component_count() == 1 and score > self.best_score:
                self.best_score = score
                self.best_selected = copy.deepcopy(selected)

            return

        if not self._remaining_connection_possible(
            graph,
            selected_count,
        ):
            return

        valid_candidates = [
            candidate
            for candidate in candidates
            if candidate.candidate_id not in used_ids
            and self._candidate_valid(graph, candidate)
        ]

        if not valid_candidates:
            return

        valid_candidates.sort(
            key=lambda candidate: float(candidate.final_score),
            reverse=True,
        )

        # Bounded search: explore only the strongest alternatives.
        for candidate in valid_candidates[: self.branch_width]:
            if self.nodes_explored >= self.max_search_nodes:
                break

            snapshot = graph.snapshot()

            graph.add_tentative_edge(candidate)
            selected.append(candidate)
            used_ids.add(candidate.candidate_id)

            self._search(
                graph=graph,
                candidates=candidates,
                selected=selected,
                used_ids=used_ids,
                score=(score + self._edge_log_score(candidate)),
            )

            # Roll back this tentative decision.
            used_ids.remove(candidate.candidate_id)
            selected.pop()
            graph.restore(snapshot)

    def solve(
        self,
        candidates: List[CandidateConnection],
    ) -> SearchResult:
        graph = GraphMemory(num_pieces=self.num_pieces)

        self.best_selected = None
        self.best_score = float("-inf")
        self.nodes_explored = 0

        self._search(
            graph=graph,
            candidates=candidates,
            selected=[],
            used_ids=set(),
            score=0.0,
        )

        return SearchResult(
            selected=self.best_selected or [],
            score=self.best_score,
            nodes_explored=self.nodes_explored,
        )


def prepare_truth_free_candidates(
    base_env,
) -> List[CandidateConnection]:
    """
    Copy candidates and replace their stored final_score with the
    non-privileged combined-model probability.

    No true-edge information is accessed here.
    """
    prepared = []

    for candidate, probability in zip(
        base_env.current_candidates,
        base_env.combined_probabilities,
    ):
        copied = copy.deepcopy(candidate)
        copied.final_score = float(probability)
        copied.uncertainty = 1.0 - float(probability)

        prepared.append(copied)

    return prepared


def evaluate_prediction(
    base_env,
    selected,
):
    """
    Evaluation happens only after search has finished.

    Ground truth is deliberately isolated from the solver.
    """
    correct = sum(
        1
        for candidate in selected
        if base_env.generator.is_true_pair(
            candidate.piece_a,
            candidate.piece_b,
        )
    )

    wrong = len(selected) - correct
    true_edge_count = len(base_env.true_edges)

    precision = correct / max(len(selected), 1)
    recall = correct / max(true_edge_count, 1)

    if precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "correct": correct,
        "wrong": wrong,
        "predicted": len(selected),
        "true_edges": true_edge_count,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def normalise_edge(
    piece_a: int,
    piece_b: int,
) -> tuple[int, int]:
    """
    Return an undirected edge in a consistent order.
    """
    piece_a = int(piece_a)
    piece_b = int(piece_b)

    return (
        min(piece_a, piece_b),
        max(piece_a, piece_b),
    )


def crop_transparent_image(
    image: Image.Image,
) -> Image.Image:
    """
    Remove empty transparent space around a puzzle-piece image.
    """
    image = image.convert("RGBA")
    alpha = image.getchannel("A")
    bounding_box = alpha.getbbox()

    if bounding_box is None:
        return image

    return image.crop(bounding_box)


def find_piece_image(
    puzzle_dir: Path,
    piece_id: int,
) -> Optional[Path]:
    """
    Locate the PNG image for one puzzle piece.
    """
    possible_paths = [
        puzzle_dir / f"piece_{piece_id:03d}.png",
        puzzle_dir / f"piece_{piece_id}.png",
        puzzle_dir / "pieces" / f"piece_{piece_id:03d}.png",
        puzzle_dir / "pieces" / f"piece_{piece_id}.png",
    ]

    for path in possible_paths:
        if path.exists():
            return path

    return None


def get_true_edge_set(base_env) -> set[tuple[int, int]]:
    """
    Extract the true adjacency set for post-search evaluation only.
    """
    true_edge_set = set()

    for edge in base_env.true_edges:
        if isinstance(edge, dict):
            piece_a = edge.get(
                "piece_a",
                edge.get("a"),
            )
            piece_b = edge.get(
                "piece_b",
                edge.get("b"),
            )
        else:
            piece_a = edge[0]
            piece_b = edge[1]

        true_edge_set.add(normalise_edge(piece_a, piece_b))

    return true_edge_set


def save_predicted_graph_image(
    puzzle_dir: Path,
    base_env,
    selected: List[CandidateConnection],
    result: SearchResult,
    metrics: dict,
    output_path: Path,
) -> None:
    """
    Render the final selected truth-free graph as an image.

    Green edge:
        selected edge is correct according to ground truth.

    Red dashed edge:
        selected edge is incorrect.

    Ground truth is used only for post-search visual evaluation.
    It is not used to build the selected graph.
    """
    puzzle_dir = Path(puzzle_dir)
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    graph = nx.Graph()

    for piece_id in range(base_env.num_pieces):
        graph.add_node(piece_id)

    true_edge_set = get_true_edge_set(base_env)

    for candidate in selected:
        pair = normalise_edge(
            candidate.piece_a,
            candidate.piece_b,
        )

        graph.add_edge(
            int(candidate.piece_a),
            int(candidate.piece_b),
            confidence=float(candidate.final_score),
            uncertainty=float(candidate.uncertainty),
            candidate_id=int(candidate.candidate_id),
            correct=pair in true_edge_set,
        )

    if graph.number_of_nodes() == 0:
        raise RuntimeError("Cannot visualise an empty graph.")

    # Spring layout is used only for displaying the graph.
    # It is not a predicted puzzle placement.
    positions = nx.spring_layout(
        graph,
        seed=42,
        k=1.4,
        iterations=500,
    )

    figure, axis = plt.subplots(figsize=(16, 12))

    correct_edges = [
        (piece_a, piece_b)
        for piece_a, piece_b, edge_data in graph.edges(data=True)
        if edge_data["correct"]
    ]

    incorrect_edges = [
        (piece_a, piece_b)
        for piece_a, piece_b, edge_data in graph.edges(data=True)
        if not edge_data["correct"]
    ]

    # Draw correct predictions.
    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=correct_edges,
        edge_color="green",
        width=4.0,
        alpha=0.80,
        ax=axis,
    )

    # Draw incorrect predictions.
    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=incorrect_edges,
        edge_color="red",
        width=4.0,
        style="dashed",
        alpha=0.90,
        ax=axis,
    )

    edge_labels = {}

    for piece_a, piece_b, edge_data in graph.edges(data=True):
        edge_labels[(piece_a, piece_b)] = f"{edge_data['confidence']:.3f}"

    nx.draw_networkx_edge_labels(
        graph,
        positions,
        edge_labels=edge_labels,
        font_size=9,
        rotate=False,
        label_pos=0.50,
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "white",
            "edgecolor": "gray",
            "alpha": 0.90,
        },
        ax=axis,
    )

    # Add the actual puzzle-piece image at each graph node.
    for piece_id, position in positions.items():
        x_position, y_position = position

        piece_path = find_piece_image(
            puzzle_dir,
            piece_id,
        )

        if piece_path is None:
            axis.scatter(
                [x_position],
                [y_position],
                s=1800,
                facecolor="white",
                edgecolor="black",
                linewidth=2,
                zorder=5,
            )

            axis.text(
                x_position,
                y_position,
                f"Piece\n{piece_id}",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                zorder=6,
            )

            continue

        try:
            piece_image = Image.open(piece_path).convert("RGBA")

            piece_image = crop_transparent_image(piece_image)

            image_array = np.asarray(piece_image)

            # Automatically reduce zoom for large piece images.
            largest_side = max(
                piece_image.width,
                piece_image.height,
            )

            if largest_side > 500:
                zoom = 0.12
            elif largest_side > 300:
                zoom = 0.16
            else:
                zoom = 0.20

            image_box = OffsetImage(
                image_array,
                zoom=zoom,
            )

            annotation = AnnotationBbox(
                image_box,
                (x_position, y_position),
                frameon=True,
                pad=0.15,
                bboxprops={
                    "boxstyle": "round,pad=0.15",
                    "edgecolor": "black",
                    "facecolor": "white",
                    "linewidth": 1.5,
                },
                zorder=5,
            )

            axis.add_artist(annotation)

            axis.annotate(
                f"Piece {piece_id}",
                xy=(x_position, y_position),
                xytext=(0, -55),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=10,
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.20",
                    "facecolor": "white",
                    "edgecolor": "black",
                    "alpha": 0.90,
                },
                zorder=7,
            )

        except Exception as error:
            print(f"Warning: could not load " f"{piece_path}: {error}")

            axis.text(
                x_position,
                y_position,
                f"Piece {piece_id}",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                zorder=6,
            )

    complete = len(selected) == base_env.num_pieces - 1

    title = (
        "Truth-Free Backtracking Puzzle Solution\n"
        f"{puzzle_dir.name} | "
        f"Complete spanning graph: {complete}\n"
        f"Predicted: {metrics['predicted']} | "
        f"Correct: {metrics['correct']} | "
        f"Wrong: {metrics['wrong']} | "
        f"Precision: {metrics['precision']:.3f} | "
        f"Recall: {metrics['recall']:.3f} | "
        f"F1: {metrics['f1']:.3f}"
    )

    axis.set_title(
        title,
        fontsize=16,
        pad=24,
    )

    legend_text = (
        "Solid green line: correct predicted adjacency\n"
        "Dashed red line: incorrect predicted adjacency\n"
        "Edge number: combined-model probability\n"
        "Node positions are a graph layout, not physical puzzle coordinates\n"
        f"Search nodes: {result.nodes_explored} | "
        f"Branch score: {result.score:.3f}"
    )

    axis.text(
        0.01,
        0.01,
        legend_text,
        transform=axis.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        horizontalalignment="left",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "white",
            "edgecolor": "black",
            "alpha": 0.92,
        },
    )

    axis.set_axis_off()
    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(figure)

    print(f"Predicted graph image saved to: " f"{output_path.resolve()}")


def save_selected_edges_text(
    selected: List[CandidateConnection],
    base_env,
    output_path: Path,
) -> None:
    """
    Save all selected edges and probabilities in a readable text file.
    """
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    true_edge_set = get_true_edge_set(base_env)

    sorted_selected = sorted(
        selected,
        key=lambda candidate: float(candidate.final_score),
        reverse=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write("Truth-Free Backtracking Selected Edges\n")
        file.write("=" * 55 + "\n\n")

        for edge_number, candidate in enumerate(
            sorted_selected,
            start=1,
        ):
            pair = normalise_edge(
                candidate.piece_a,
                candidate.piece_b,
            )

            result_label = "CORRECT" if pair in true_edge_set else "WRONG"

            file.write(
                f"{edge_number:02d}. "
                f"Piece {candidate.piece_a:03d} "
                f"<-> Piece {candidate.piece_b:03d} | "
                f"probability={candidate.final_score:.6f} | "
                f"uncertainty={candidate.uncertainty:.6f} | "
                f"{result_label}\n"
            )

    print(f"Selected-edge report saved to: " f"{output_path.resolve()}")


def evaluate(args):
    env = MultiPuzzleGymEnv(
        dataset_dir=args.dataset_dir,
        top_k=66,
        max_steps=90,
        seed=123,
        visual_model_path=("models/visual_context_clean_split.pt"),
        combined_model_path=("models/" "combined_resnet_no_bbox_strict_clean.pt"),
    )

    totals = {
        "correct": 0,
        "wrong": 0,
        "predicted": 0,
        "true_edges": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "search_nodes": 0,
        "complete": 0,
    }

    puzzle_dirs = list(env.puzzle_dirs)

    output_root = Path(args.output_dir)
    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for puzzle_dir in puzzle_dirs:
        puzzle_dir = Path(puzzle_dir)

        # Force one unique test puzzle.
        env.puzzle_dirs = [puzzle_dir]
        env.reset()

        base_env = env.current_env

        # Search input contains predictions only.
        candidates = prepare_truth_free_candidates(base_env)

        solver = BoundedBacktrackingSolver(
            num_pieces=base_env.num_pieces,
            branch_width=args.branch_width,
            max_degree=args.max_degree,
            min_probability=args.min_probability,
            max_search_nodes=args.max_search_nodes,
        )

        result = solver.solve(candidates)

        # Ground truth is accessed only now,
        # after the graph has been frozen.
        metrics = evaluate_prediction(
            base_env,
            result.selected,
        )

        complete = len(result.selected) == base_env.num_pieces - 1

        totals["correct"] += metrics["correct"]
        totals["wrong"] += metrics["wrong"]
        totals["predicted"] += metrics["predicted"]
        totals["true_edges"] += metrics["true_edges"]
        totals["precision"] += metrics["precision"]
        totals["recall"] += metrics["recall"]
        totals["f1"] += metrics["f1"]
        totals["search_nodes"] += result.nodes_explored
        totals["complete"] += int(complete)

        puzzle_output_dir = output_root / puzzle_dir.name

        puzzle_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        graph_image_path = puzzle_output_dir / "predicted_graph.png"

        edge_report_path = puzzle_output_dir / "selected_edges.txt"

        save_predicted_graph_image(
            puzzle_dir=puzzle_dir,
            base_env=base_env,
            selected=result.selected,
            result=result,
            metrics=metrics,
            output_path=graph_image_path,
        )

        save_selected_edges_text(
            selected=result.selected,
            base_env=base_env,
            output_path=edge_report_path,
        )

        print(
            f"{puzzle_dir.name}: "
            f"complete={complete}, "
            f"predicted={metrics['predicted']}, "
            f"correct={metrics['correct']}, "
            f"wrong={metrics['wrong']}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, "
            f"f1={metrics['f1']:.3f}, "
            f"search_nodes={result.nodes_explored}, "
            f"branch_score={result.score:.3f}"
        )

    count = len(puzzle_dirs)

    if count == 0:
        print(
            "No puzzle directories were found in:",
            args.dataset_dir,
        )
        return

    print("\n===== Truth-Free Backtracking Summary =====")
    print("Unique puzzles:", count)
    print(
        "Complete spanning graphs:",
        totals["complete"],
        "/",
        count,
    )
    print(
        "Avg predicted edges:",
        totals["predicted"] / count,
    )
    print(
        "Avg correct:",
        totals["correct"] / count,
    )
    print(
        "Avg wrong:",
        totals["wrong"] / count,
    )
    print(
        "Avg precision:",
        totals["precision"] / count,
    )
    print(
        "Avg recall:",
        totals["recall"] / count,
    )
    print(
        "Avg F1:",
        totals["f1"] / count,
    )
    print(
        "Avg search nodes:",
        totals["search_nodes"] / count,
    )
    print(
        "Micro precision:",
        totals["correct"] / max(totals["predicted"], 1),
    )
    print(
        "Micro recall:",
        totals["correct"] / max(totals["true_edges"], 1),
    )
    print(
        "Saved visual results to:",
        output_root.resolve(),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Truth-free bounded graph " "backtracking evaluation")
    )

    parser.add_argument(
        "--dataset-dir",
        default="data/ppo_puzzles/test",
    )

    parser.add_argument(
        "--output-dir",
        default=("outputs/" "truth_free_backtracking_visualisations"),
    )

    parser.add_argument(
        "--branch-width",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max-degree",
        type=int,
        default=7,
    )

    parser.add_argument(
        "--min-probability",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--max-search-nodes",
        type=int,
        default=25000,
    )

    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
