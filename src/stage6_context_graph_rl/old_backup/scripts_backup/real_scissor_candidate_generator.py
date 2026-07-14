import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
from PIL import Image

from env.graph_memory import CandidateConnection


@dataclass
class RealPieceInfo:
    piece_id: int
    bbox: List[int]
    mask_path: str
    piece_image_path: str
    area: float
    mean_colour: np.ndarray


class RealScissorCandidateGenerator:
    """
    Candidate generator for non-lock irregular scissor-like pieces.

    Important:
    - true_edges are loaded only for reward/evaluation.
    - Candidate features are computed from piece images, masks, and bbox geometry.
    - The policy must not receive true_edges directly.
    """

    def __init__(
        self,
        puzzle_dir: str,
        top_k: int = 20,
        seed: int = 42
    ):
        self.puzzle_dir = Path(puzzle_dir)
        self.top_k = top_k
        self.rng = random.Random(seed)

        self.metadata = self._load_metadata()
        self.pieces = self._load_pieces()
        self.true_edges = self._load_true_edges()

    def _load_metadata(self):
        with open(self.puzzle_dir / "metadata.json", "r") as f:
            return json.load(f)

    def _load_true_edges(self) -> Set[Tuple[int, int]]:
        edges = set()
        for a, b in self.metadata["true_edges"]:
            a = int(a)
            b = int(b)
            edges.add((min(a, b), max(a, b)))
        return edges

    def _load_pieces(self) -> List[RealPieceInfo]:
        pieces = []

        for p in self.metadata["pieces"]:
            pid = int(p["piece_id"])
            bbox = list(map(int, p["bbox"]))

            mask_path = self.puzzle_dir / p["mask_path"]
            piece_image_path = self.puzzle_dir / p["piece_image_path"]

            mask = Image.open(mask_path).convert("L")
            mask_arr = np.array(mask) > 0
            area = float(mask_arr.sum())

            img = Image.open(piece_image_path).convert("RGBA")
            img_arr = np.array(img)

            alpha = img_arr[:, :, 3] > 0
            if alpha.sum() > 0:
                mean_colour = img_arr[:, :, :3][alpha].mean(axis=0)
            else:
                mean_colour = np.array([0.0, 0.0, 0.0])

            pieces.append(
                RealPieceInfo(
                    piece_id=pid,
                    bbox=bbox,
                    mask_path=str(mask_path),
                    piece_image_path=str(piece_image_path),
                    area=area,
                    mean_colour=mean_colour
                )
            )

        return sorted(pieces, key=lambda x: x.piece_id)

    def _edge_key(self, a: int, b: int):
        return (min(a, b), max(a, b))

    def is_true_pair(self, a: int, b: int) -> bool:
        return self._edge_key(a, b) in self.true_edges

    def _bbox_distance_score(self, p1: RealPieceInfo, p2: RealPieceInfo) -> float:
        x1a, y1a, x2a, y2a = p1.bbox
        x1b, y1b, x2b, y2b = p2.bbox

        cax = (x1a + x2a) / 2.0
        cay = (y1a + y2a) / 2.0
        cbx = (x1b + x2b) / 2.0
        cby = (y1b + y2b) / 2.0

        dist = ((cax - cbx) ** 2 + (cay - cby) ** 2) ** 0.5

        diag = (self.metadata["image_width"] ** 2 + self.metadata["image_height"] ** 2) ** 0.5
        score = 1.0 - min(dist / diag, 1.0)

        return float(score)

    def _area_similarity_score(self, p1: RealPieceInfo, p2: RealPieceInfo) -> float:
        small = min(p1.area, p2.area)
        large = max(p1.area, p2.area)
        if large <= 0:
            return 0.0
        return float(small / large)

    def _colour_similarity_score(self, p1: RealPieceInfo, p2: RealPieceInfo) -> float:
        diff = np.linalg.norm(p1.mean_colour - p2.mean_colour)
        max_diff = (255.0 ** 2 * 3) ** 0.5
        score = 1.0 - min(diff / max_diff, 1.0)
        return float(score)

    def generate_candidates(self, num_false_candidates: int = 60) -> List[CandidateConnection]:
        """
        Create true and false candidates.

        True candidates are included so RL has solvable training episodes.
        False candidates are added as distractors.
        """
        candidates = []
        candidate_id = 0

        piece_by_id = {p.piece_id: p for p in self.pieces}

        # Add true candidates
        for a, b in sorted(self.true_edges):
            p1 = piece_by_id[a]
            p2 = piece_by_id[b]

            c = self._make_candidate(candidate_id, p1, p2)
            candidates.append(c)
            candidate_id += 1

        # Add false candidates
        all_pairs = []
        ids = [p.piece_id for p in self.pieces]

        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if not self.is_true_pair(a, b):
                    all_pairs.append((a, b))

        self.rng.shuffle(all_pairs)
        false_pairs = all_pairs[:num_false_candidates]

        for a, b in false_pairs:
            p1 = piece_by_id[a]
            p2 = piece_by_id[b]

            c = self._make_candidate(candidate_id, p1, p2)
            candidates.append(c)
            candidate_id += 1

        # Sort by final score so top_k contains strong candidates
        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates

    def _make_candidate(
        self,
        candidate_id: int,
        p1: RealPieceInfo,
        p2: RealPieceInfo
    ) -> CandidateConnection:
        colour_score = self._colour_similarity_score(p1, p2)
        geometry_score = self._bbox_distance_score(p1, p2)
        texture_score = colour_score
        context_score = 0.5 * colour_score + 0.5 * geometry_score
        boundary_score = geometry_score

        scores = [
            boundary_score,
            colour_score,
            texture_score,
            context_score,
            geometry_score
        ]

        final_score = (
            0.25 * boundary_score +
            0.25 * colour_score +
            0.15 * texture_score +
            0.20 * context_score +
            0.15 * geometry_score
        )

        uncertainty = max(scores) - min(scores)

        return CandidateConnection(
            candidate_id=candidate_id,
            piece_a=p1.piece_id,
            piece_b=p2.piece_id,
            segment_a=0,
            segment_b=0,
            rotation=0.0,
            dx=0.0,
            dy=0.0,
            boundary_score=float(boundary_score),
            colour_score=float(colour_score),
            texture_score=float(texture_score),
            context_score=float(context_score),
            geometry_score=float(geometry_score),
            final_score=float(final_score),
            uncertainty=float(uncertainty)
        )

    def top_k_candidates(self, candidates: List[CandidateConnection]):
        return candidates[:self.top_k]