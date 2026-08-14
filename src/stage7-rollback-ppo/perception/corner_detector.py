"""Truth-free rectangular-puzzle corner detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from boundary_features import calculate_all_side_features
from contour_extractor import load_piece_boundary


@dataclass(frozen=True)
class CornerPrediction:
    piece_id: int
    is_corner: bool
    corner_type: str
    corner_score: float
    first_side_score: float
    second_side_score: float
    side_scores: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


CORNER_PAIRS = {
    "top_left": ("top", "left"),
    "top_right": ("top", "right"),
    "bottom_left": ("bottom", "left"),
    "bottom_right": ("bottom", "right"),
}


def pair_score(first: float, second: float) -> float:
    """
    Score two adjacent outer-side candidates.

    The geometric mean prevents one very strong side from hiding one
    extremely weak side.
    """
    return float(np.sqrt(max(first, 0.0) * max(second, 0.0)))


def detect_corner(
    image_path: str | Path,
    piece_id: int,
    threshold: float = 0.18,
    side_tolerance: int = 3,
) -> CornerPrediction:
    """
    Detect whether an isolated piece is likely to be a puzzle corner.

    Inference inputs:
        - local piece image
        - local alpha mask

    Privileged metadata is not used.
    """
    _, boundary = load_piece_boundary(image_path)

    features = calculate_all_side_features(
        boundary,
        tolerance=side_tolerance,
    )

    side_scores = {
        side: feature.straightness_score
        for side, feature in features.items()
    }

    corner_scores = {}

    for corner_type, (first_side, second_side) in CORNER_PAIRS.items():
        corner_scores[corner_type] = pair_score(
            side_scores[first_side],
            side_scores[second_side],
        )

    best_corner = max(corner_scores, key=corner_scores.get)
    best_score = float(corner_scores[best_corner])

    first_side, second_side = CORNER_PAIRS[best_corner]

    return CornerPrediction(
        piece_id=int(piece_id),
        is_corner=best_score >= threshold,
        corner_type=best_corner if best_score >= threshold else "none",
        corner_score=best_score,
        first_side_score=float(side_scores[first_side]),
        second_side_score=float(side_scores[second_side]),
        side_scores=side_scores,
    )
