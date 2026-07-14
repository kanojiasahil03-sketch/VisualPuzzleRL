import random
from typing import List, Tuple, Set

from env.graph_memory import CandidateConnection


class SyntheticCandidateGenerator:
    """
    Synthetic candidate generator for testing.

    This does NOT use ground truth as a hidden mask during inference.
    Ground truth is only used here for evaluation and for simulating
    whether a candidate is actually correct.
    """

    def __init__(
        self,
        num_pieces: int,
        segments_per_piece: int = 6,
        seed: int = 42
    ):
        self.num_pieces = num_pieces
        self.segments_per_piece = segments_per_piece
        self.rng = random.Random(seed)

    def generate_true_connections(self) -> Set[Tuple[int, int]]:
        """
        Creates a simple chain ground truth:
        0-1, 1-2, 2-3, ...
        This is only for testing Recall@K and reward later.
        """
        true_edges = set()
        for i in range(self.num_pieces - 1):
            true_edges.add((i, i + 1))
        return true_edges

    def _is_true_pair(self, piece_a: int, piece_b: int, true_edges: Set[Tuple[int, int]]) -> bool:
        return (piece_a, piece_b) in true_edges or (piece_b, piece_a) in true_edges

    def _make_candidate(
        self,
        candidate_id: int,
        piece_a: int,
        piece_b: int,
        is_true: bool,
        segment_a=None,
        segment_b=None
    ) -> CandidateConnection:
        if segment_a is None:
            segment_a = self.rng.randint(0, self.segments_per_piece - 1)

        if segment_b is None:
            segment_b = self.rng.randint(0, self.segments_per_piece - 1)
        rotation = self.rng.choice([0.0, 90.0, 180.0, 270.0])
        dx = self.rng.uniform(-20.0, 20.0)
        dy = self.rng.uniform(-20.0, 20.0)

        if is_true:
            boundary_score = self.rng.uniform(0.65, 1.00)
            colour_score = self.rng.uniform(0.55, 1.00)
            texture_score = self.rng.uniform(0.55, 1.00)
            context_score = self.rng.uniform(0.50, 1.00)
            geometry_score = self.rng.uniform(0.60, 1.00)
        else:
            boundary_score = self.rng.uniform(0.00, 0.85)
            colour_score = self.rng.uniform(0.00, 0.80)
            texture_score = self.rng.uniform(0.00, 0.80)
            context_score = self.rng.uniform(0.00, 0.75)
            geometry_score = self.rng.uniform(0.00, 0.80)

        final_score = (
            0.30 * boundary_score +
            0.20 * colour_score +
            0.20 * texture_score +
            0.20 * context_score +
            0.10 * geometry_score
        )

        scores = [
            boundary_score,
            colour_score,
            texture_score,
            context_score,
            geometry_score
        ]

        # high disagreement = high uncertainty
        uncertainty = max(scores) - min(scores)

        return CandidateConnection(
            candidate_id=candidate_id,
            piece_a=piece_a,
            piece_b=piece_b,
            segment_a=segment_a,
            segment_b=segment_b,
            rotation=rotation,
            dx=dx,
            dy=dy,
            boundary_score=boundary_score,
            colour_score=colour_score,
            texture_score=texture_score,
            context_score=context_score,
            geometry_score=geometry_score,
            final_score=final_score,
            uncertainty=uncertainty
        )

    def generate_candidates(
        self,
        true_edges: Set[Tuple[int, int]],
        num_false_candidates: int = 30
    ) -> Tuple[List[CandidateConnection], Set[Tuple[int, int]]]:
        candidates = []
        candidate_id = 0

        # include true candidates
        for piece_a, piece_b in sorted(true_edges):
            # For chain edges i-(i+1):
            # left/internal segment pattern avoids accidental conflicts.
            # piece_a uses segment 1, piece_b uses segment 0.
            candidates.append(
                self._make_candidate(
                    candidate_id,
                    piece_a,
                    piece_b,
                    is_true=True,
                    segment_a=1,
                    segment_b=0
                )
            )
            candidate_id += 1

        # add false candidates
        while len(candidates) < len(true_edges) + num_false_candidates:
            piece_a = self.rng.randint(0, self.num_pieces - 1)
            piece_b = self.rng.randint(0, self.num_pieces - 1)

            if piece_a == piece_b:
                continue

            if self._is_true_pair(piece_a, piece_b, true_edges):
                continue

            candidates.append(
                self._make_candidate(candidate_id, piece_a, piece_b, is_true=False)
            )
            candidate_id += 1

        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates, true_edges

    def top_k(self, candidates: List[CandidateConnection], k: int) -> List[CandidateConnection]:
        return candidates[:k]

    def recall_at_k(
        self,
        candidates: List[CandidateConnection],
        true_edges: Set[Tuple[int, int]],
        k: int
    ) -> float:
        top_candidates = self.top_k(candidates, k)

        found = 0
        for edge in true_edges:
            a, b = edge
            for c in top_candidates:
                if (c.piece_a == a and c.piece_b == b) or (c.piece_a == b and c.piece_b == a):
                    found += 1
                    break

        return found / max(len(true_edges), 1)