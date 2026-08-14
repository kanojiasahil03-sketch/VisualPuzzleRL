"""Split an ordered closed contour into boundary segments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from contour_extractor import load_piece_contour


@dataclass(frozen=True)
class BoundarySegment:
    piece_id: int
    segment_id: int
    start_index: int
    end_index: int
    point_count: int
    arc_length: float
    chord_length: float
    straightness: float
    mean_curvature: float
    max_curvature: float
    orientation_degrees: float
    points: np.ndarray

    def to_dict(self, include_points: bool = False) -> dict:
        data = asdict(self)

        if include_points:
            data["points"] = self.points.tolist()
        else:
            data.pop("points", None)

        return data


def circular_smooth(
    contour: np.ndarray,
    window: int = 9,
) -> np.ndarray:
    """Smooth a closed contour using a circular moving average."""
    contour = np.asarray(contour, dtype=np.float64)

    if window <= 1:
        return contour.copy()

    if window % 2 == 0:
        window += 1

    radius = window // 2
    result = np.zeros_like(contour)

    for offset in range(-radius, radius + 1):
        result += np.roll(contour, offset, axis=0)

    return result / window


def calculate_curvature(
    contour: np.ndarray,
    window: int = 5,
) -> np.ndarray:
    """
    Calculate turning-angle curvature for every contour point.

    Output is in radians, from zero for locally straight regions to pi
    for an extreme reversal.
    """
    contour = np.asarray(contour, dtype=np.float64)
    count = len(contour)

    if count < 3:
        raise ValueError("Contour requires at least three points.")

    window = max(1, min(int(window), max(1, count // 4)))

    previous = np.roll(contour, window, axis=0)
    following = np.roll(contour, -window, axis=0)

    vector_a = contour - previous
    vector_b = following - contour

    norm_a = np.linalg.norm(vector_a, axis=1)
    norm_b = np.linalg.norm(vector_b, axis=1)

    denominator = np.maximum(norm_a * norm_b, 1e-8)
    cosine = np.sum(vector_a * vector_b, axis=1) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.arccos(cosine)


def circular_runs(mask: np.ndarray) -> list[np.ndarray]:
    """Return contiguous True-index runs from a circular boolean array."""
    mask = np.asarray(mask, dtype=bool)
    count = len(mask)

    if count == 0 or not np.any(mask):
        return []

    if np.all(mask):
        return [np.arange(count, dtype=np.int32)]

    false_index = int(np.flatnonzero(~mask)[0])
    rotated = np.roll(mask, -false_index)

    runs = []
    start = None

    for index, value in enumerate(rotated):
        if value and start is None:
            start = index
        elif not value and start is not None:
            indices = np.arange(start, index, dtype=np.int32)
            runs.append((indices + false_index) % count)
            start = None

    if start is not None:
        indices = np.arange(start, count, dtype=np.int32)
        runs.append((indices + false_index) % count)

    return runs


def split_long_run(
    indices: np.ndarray,
    curvature: np.ndarray,
    minimum_points: int,
) -> list[np.ndarray]:
    """
    Split a long run at strong internal curvature peaks.

    This avoids merging multiple neighbouring physical edges into one
    oversized segment.
    """
    if len(indices) < minimum_points * 2:
        return [indices]

    local_curvature = curvature[indices]
    threshold = max(
        float(np.percentile(local_curvature, 90)),
        0.20,
    )

    candidate_positions = np.flatnonzero(local_curvature >= threshold)

    accepted = []
    last_position = -minimum_points

    for position in candidate_positions:
        if (
            position >= minimum_points
            and len(indices) - position >= minimum_points
            and position - last_position >= minimum_points
        ):
            accepted.append(int(position))
            last_position = int(position)

    if not accepted:
        return [indices]

    pieces = []
    start = 0

    for stop in accepted:
        if stop - start >= minimum_points:
            pieces.append(indices[start:stop])
            start = stop

    if len(indices) - start >= minimum_points:
        pieces.append(indices[start:])

    return pieces or [indices]


def segment_measurements(points: np.ndarray) -> dict[str, float]:
    """Calculate geometric measurements for one ordered segment."""
    differences = np.diff(points, axis=0)
    arc_length = float(np.linalg.norm(differences, axis=1).sum())

    chord_vector = points[-1] - points[0]
    chord_length = float(np.linalg.norm(chord_vector))

    straightness = chord_length / max(arc_length, 1e-8)
    orientation = float(
        np.degrees(np.arctan2(chord_vector[1], chord_vector[0]))
    )

    return {
        "arc_length": arc_length,
        "chord_length": chord_length,
        "straightness": float(np.clip(straightness, 0.0, 1.0)),
        "orientation_degrees": orientation,
    }


def segment_boundary(
    contour: np.ndarray,
    piece_id: int,
    smoothing_window: int = 9,
    curvature_window: int = 5,
    curvature_threshold: float = 0.16,
    minimum_points: int = 12,
) -> tuple[np.ndarray, np.ndarray, list[BoundarySegment]]:
    """
    Split a closed contour into low-curvature boundary segments.

    Segments receive stable integer IDs within each piece.
    """
    contour = np.asarray(contour, dtype=np.float64)
    smoothed = circular_smooth(contour, window=smoothing_window)
    curvature = calculate_curvature(
        smoothed,
        window=curvature_window,
    )

    low_curvature = curvature <= curvature_threshold
    runs = circular_runs(low_curvature)

    split_runs = []

    for run in runs:
        if len(run) < minimum_points:
            continue

        split_runs.extend(
            split_long_run(
                indices=run,
                curvature=curvature,
                minimum_points=minimum_points,
            )
        )

    segments = []

    for segment_id, indices in enumerate(split_runs):
        if len(indices) < minimum_points:
            continue

        points = smoothed[indices]
        measurements = segment_measurements(points)

        segment_curvature = curvature[indices]

        segments.append(
            BoundarySegment(
                piece_id=int(piece_id),
                segment_id=len(segments),
                start_index=int(indices[0]),
                end_index=int(indices[-1]),
                point_count=int(len(indices)),
                arc_length=measurements["arc_length"],
                chord_length=measurements["chord_length"],
                straightness=measurements["straightness"],
                mean_curvature=float(segment_curvature.mean()),
                max_curvature=float(segment_curvature.max()),
                orientation_degrees=measurements[
                    "orientation_degrees"
                ],
                points=points.copy(),
            )
        )

    return smoothed, curvature, segments


def extract_piece_segments(
    image_path: str | Path,
    piece_id: int,
    spacing: float = 2.0,
    smoothing_window: int = 9,
    curvature_window: int = 5,
    curvature_threshold: float = 0.16,
    minimum_points: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[BoundarySegment]]:
    """Load one piece and return mask, contour, curvature and segments."""
    mask, _, contour = load_piece_contour(
        image_path,
        spacing=spacing,
    )

    smoothed, curvature, segments = segment_boundary(
        contour=contour,
        piece_id=piece_id,
        smoothing_window=smoothing_window,
        curvature_window=curvature_window,
        curvature_threshold=curvature_threshold,
        minimum_points=minimum_points,
    )

    return mask, smoothed, curvature, segments
