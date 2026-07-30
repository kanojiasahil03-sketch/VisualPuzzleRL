from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image


@dataclass
class BoundarySegment:
    piece_id: int
    segment_id: int

    # Ordered contour coordinates in local mask coordinates: [x, y]
    points: np.ndarray

    start_point: np.ndarray
    end_point: np.ndarray
    midpoint: np.ndarray

    length: float
    tangent: np.ndarray


def load_binary_mask(mask_path: str | Path) -> np.ndarray:
    """
    Load a piece mask as a 2-D boolean array.
    """
    mask = np.array(Image.open(mask_path).convert("L"))
    return mask > 0


def extract_largest_contour(mask: np.ndarray) -> np.ndarray:
    """
    Extract the largest external contour.

    Returns:
        Array with shape [N, 2], using [x, y] coordinates.
    """
    if mask.ndim != 2:
        raise ValueError(
            f"Expected a 2-D mask, received shape {mask.shape}."
        )

    mask_uint8 = (mask.astype(np.uint8) * 255)

    contours, _ = cv2.findContours(
        mask_uint8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        raise ValueError("No external contour found in mask.")

    contour = max(contours, key=cv2.contourArea)

    # OpenCV returns [N, 1, 2].
    contour = contour[:, 0, :].astype(np.float32)

    if len(contour) < 3:
        raise ValueError(
            f"Contour contains only {len(contour)} points."
        )

    return contour


def _closed_segment_lengths(contour: np.ndarray) -> np.ndarray:
    """
    Calculate distances between consecutive contour points,
    including the final-to-first connection.
    """
    next_points = np.roll(contour, shift=-1, axis=0)
    return np.linalg.norm(next_points - contour, axis=1)


def resample_closed_contour(
    contour: np.ndarray,
    num_points: int,
) -> np.ndarray:
    """
    Uniformly resample a closed contour by arc length.
    """
    if num_points < 3:
        raise ValueError("num_points must be at least 3.")

    segment_lengths = _closed_segment_lengths(contour)
    total_length = float(segment_lengths.sum())

    if total_length <= 0:
        raise ValueError("Contour has zero perimeter.")

    cumulative = np.concatenate(
        [
            np.array([0.0], dtype=np.float32),
            np.cumsum(segment_lengths),
        ]
    )

    closed_contour = np.vstack([contour, contour[0]])

    target_distances = np.linspace(
        0.0,
        total_length,
        num=num_points,
        endpoint=False,
        dtype=np.float32,
    )

    sampled = np.zeros((num_points, 2), dtype=np.float32)

    for index, distance in enumerate(target_distances):
        edge_index = int(
            np.searchsorted(
                cumulative,
                distance,
                side="right",
            ) - 1
        )

        edge_index = min(edge_index, len(contour) - 1)

        edge_start_distance = cumulative[edge_index]
        edge_length = segment_lengths[edge_index]

        if edge_length <= 1e-8:
            sampled[index] = closed_contour[edge_index]
            continue

        interpolation = (
            distance - edge_start_distance
        ) / edge_length

        start = closed_contour[edge_index]
        end = closed_contour[edge_index + 1]

        sampled[index] = (
            start + interpolation * (end - start)
        )

    return sampled


def _polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0

    differences = np.diff(points, axis=0)
    return float(
        np.linalg.norm(differences, axis=1).sum()
    )


def _normalise_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))

    if norm <= 1e-8:
        return np.zeros(2, dtype=np.float32)

    return (vector / norm).astype(np.float32)


def split_contour_into_segments(
    contour: np.ndarray,
    piece_id: int,
    num_segments: int = 12,
    points_per_segment: int = 32,
) -> List[BoundarySegment]:
    """
    Split a closed contour into approximately equal arc-length segments.

    This is an initial geometric segmentation. It does not yet identify
    the original cut lines or true neighbouring boundary regions.
    """
    if num_segments < 2:
        raise ValueError("num_segments must be at least 2.")

    if points_per_segment < 3:
        raise ValueError(
            "points_per_segment must be at least 3."
        )

    total_points = num_segments * points_per_segment

    sampled = resample_closed_contour(
        contour=contour,
        num_points=total_points,
    )

    segments: List[BoundarySegment] = []

    for segment_id in range(num_segments):
        start_index = segment_id * points_per_segment
        end_index = start_index + points_per_segment

        points = sampled[start_index:end_index].copy()

        # Include the first point of the following segment so that
        # adjacent segments meet without a visible gap.
        next_index = end_index % total_points
        points = np.vstack([points, sampled[next_index]])

        start_point = points[0].copy()
        end_point = points[-1].copy()
        midpoint = points[len(points) // 2].copy()

        tangent = _normalise_vector(
            end_point - start_point
        )

        segments.append(
            BoundarySegment(
                piece_id=int(piece_id),
                segment_id=int(segment_id),
                points=points.astype(np.float32),
                start_point=start_point.astype(np.float32),
                end_point=end_point.astype(np.float32),
                midpoint=midpoint.astype(np.float32),
                length=_polyline_length(points),
                tangent=tangent,
            )
        )

    return segments


def extract_boundary_segments(
    mask_path: str | Path,
    piece_id: int,
    num_segments: int = 12,
    points_per_segment: int = 32,
) -> List[BoundarySegment]:
    """
    Complete mask-to-segments pipeline.
    """
    mask = load_binary_mask(mask_path)
    contour = extract_largest_contour(mask)

    return split_contour_into_segments(
        contour=contour,
        piece_id=piece_id,
        num_segments=num_segments,
        points_per_segment=points_per_segment,
    )
