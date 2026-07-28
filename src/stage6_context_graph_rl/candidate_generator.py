import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
from PIL import Image

from graph_memory import CandidateConnection


@dataclass
class CutPieceInfo:
    piece_id: int
    bbox: List[int]
    mask_path: str
    piece_image_path: str
    area: float
    perimeter: float
    mean_colour: np.ndarray
    boundary_colour: np.ndarray


class CutCandidateGenerator:
    """
    Candidate generator for simulated irregular cut pieces.

    Policy input:
    - candidate scores
    - uncertainty
    - graph state

    Not policy input:
    - true_edges
    - original reference image
    - metadata labels
    """

    def __init__(
        self,
        puzzle_dir: str,
        top_k: int = 66,
        seed: int = 42,
        scoring_mode: str = "with_bbox",
    ):
        if scoring_mode not in {"with_bbox", "no_bbox"}:
            raise ValueError("scoring_mode must be 'with_bbox' or 'no_bbox'")

        self.scoring_mode = scoring_mode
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

    def _mask_boundary(self, mask):
        boundary = np.zeros_like(mask, dtype=bool)

        boundary[1:, :] |= mask[1:, :] != mask[:-1, :]
        boundary[:-1, :] |= mask[1:, :] != mask[:-1, :]
        boundary[:, 1:] |= mask[:, 1:] != mask[:, :-1]
        boundary[:, :-1] |= mask[:, 1:] != mask[:, :-1]

        return boundary & mask

    def _load_pieces(self):
        pieces = []

        for p in self.metadata["pieces"]:
            pid = int(p["piece_id"])
            bbox = list(map(int, p["bbox"]))

            mask_path = self.puzzle_dir / p["mask_path"]
            piece_image_path = self.puzzle_dir / p["piece_image_path"]

            mask = np.array(Image.open(mask_path).convert("L")) > 0
            img = np.array(Image.open(piece_image_path).convert("RGBA"))

            alpha = img[:, :, 3] > 0
            area = float(alpha.sum())

            if area > 0:
                mean_colour = img[:, :, :3][alpha].mean(axis=0)
            else:
                mean_colour = np.array([0.0, 0.0, 0.0])

            boundary = self._mask_boundary(mask)
            perimeter = float(boundary.sum())

            if boundary.sum() > 0:
                boundary_colour = img[:, :, :3][boundary].mean(axis=0)
            else:
                boundary_colour = mean_colour.copy()

            pieces.append(
                CutPieceInfo(
                    piece_id=pid,
                    bbox=bbox,
                    mask_path=str(mask_path),
                    piece_image_path=str(piece_image_path),
                    area=area,
                    perimeter=perimeter,
                    mean_colour=mean_colour,
                    boundary_colour=boundary_colour,
                )
            )

        return sorted(pieces, key=lambda x: x.piece_id)

    def _edge_key(self, a, b):
        return (min(int(a), int(b)), max(int(a), int(b)))

    def is_true_pair(self, a, b):
        return self._edge_key(a, b) in self.true_edges

    def _colour_similarity(self, c1, c2):
        diff = np.linalg.norm(c1 - c2)
        max_diff = np.sqrt(3 * (255.0**2))
        return float(1.0 - min(diff / max_diff, 1.0))

    def _ratio_similarity(self, a, b):
        small = min(a, b)
        large = max(a, b)
        if large <= 0:
            return 0.0
        return float(small / large)

    def _bbox_adjacency_score(self, bbox1, bbox2):
        """
        Measures whether two piece bounding boxes are spatially close in the
        original simulated cut layout.

        This is a training-time simulated-cut feature.
        Later, for real cut pieces, this should be replaced by boundary matching.
        """
        x1a, y1a, x2a, y2a = bbox1
        x1b, y1b, x2b, y2b = bbox2

        # horizontal gap
        if x2a < x1b:
            gap_x = x1b - x2a
        elif x2b < x1a:
            gap_x = x1a - x2b
        else:
            gap_x = 0

        # vertical gap
        if y2a < y1b:
            gap_y = y1b - y2a
        elif y2b < y1a:
            gap_y = y1a - y2b
        else:
            gap_y = 0

        gap = (gap_x**2 + gap_y**2) ** 0.5

        # Convert distance to score.
        # Nearby boxes get high score, far boxes get low score.
        return float(1.0 / (1.0 + gap / 30.0))

    def _make_candidate(self, candidate_id, p1, p2):
        colour_score = self._colour_similarity(p1.mean_colour, p2.mean_colour)
        boundary_score = self._colour_similarity(p1.boundary_colour, p2.boundary_colour)
        area_score = self._ratio_similarity(p1.area, p2.area)
        perimeter_score = self._ratio_similarity(p1.perimeter, p2.perimeter)
        bbox_score = self._bbox_adjacency_score(p1.bbox, p2.bbox)

        texture_score = 0.5 * colour_score + 0.5 * boundary_score
        geometry_score = 0.5 * area_score + 0.5 * perimeter_score
        context_score = 0.5 * texture_score + 0.5 * geometry_score

        if self.scoring_mode == "no_bbox":
            scores = [
                boundary_score,
                colour_score,
                texture_score,
                context_score,
                geometry_score,
            ]
        else:
            scores = [
                bbox_score,
                boundary_score,
                colour_score,
                texture_score,
                context_score,
                geometry_score,
            ]

        final_score_with_bbox = (
            0.25 * bbox_score
            + 0.25 * boundary_score
            + 0.15 * colour_score
            + 0.15 * texture_score
            + 0.10 * context_score
            + 0.10 * geometry_score
        )

        final_score_no_bbox = (
            0.333 * boundary_score
            + 0.200 * colour_score
            + 0.200 * texture_score
            + 0.133 * context_score
            + 0.133 * geometry_score
        )

        if self.scoring_mode == "no_bbox":
            final_score = final_score_no_bbox
        else:
            final_score = final_score_with_bbox

        uncertainty = max(scores) - min(scores)

        return CandidateConnection(
            candidate_id=candidate_id,
            piece_a=p1.piece_id,
            piece_b=p2.piece_id,
            segment_a=-1,
            segment_b=-1,
            rotation=0.0,
            dx=0.0,
            dy=0.0,
            boundary_score=float(boundary_score),
            colour_score=float(colour_score),
            texture_score=float(texture_score),
            context_score=float(context_score),
            geometry_score=float(geometry_score),
            final_score=float(final_score),
            uncertainty=float(uncertainty),
        )

    def generate_candidates(self):
        candidates = []
        candidate_id = 0

        piece_by_id = {p.piece_id: p for p in self.pieces}
        ids = sorted(piece_by_id.keys())

        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                p1 = piece_by_id[a]
                p2 = piece_by_id[b]
                candidates.append(self._make_candidate(candidate_id, p1, p2))
                candidate_id += 1

        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates[: self.top_k]
