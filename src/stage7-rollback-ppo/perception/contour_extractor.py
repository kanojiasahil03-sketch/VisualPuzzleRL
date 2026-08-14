"""Mask, boundary and ordered-contour extraction without OpenCV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


# Clockwise Moore-neighbour order in (dx, dy).
NEIGHBOURS_8 = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
)


def load_mask(image_path: str | Path) -> np.ndarray:
    """Load a boolean mask from an RGBA piece image or grayscale mask."""
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    image = Image.open(path)

    if image.mode == "RGBA":
        array = np.asarray(image)
        mask = array[..., 3] > 0
    else:
        mask = np.asarray(image.convert("L")) > 0

    if mask.ndim != 2:
        raise ValueError(f"Expected a two-dimensional mask, got {mask.shape}")

    if not np.any(mask):
        raise ValueError(f"Mask contains no foreground pixels: {path}")

    return mask.astype(bool)


def binary_erosion_8(mask: np.ndarray) -> np.ndarray:
    """Perform one iteration of eight-connected binary erosion."""
    mask = np.asarray(mask, dtype=bool)

    if mask.ndim != 2:
        raise ValueError("Mask must be two-dimensional.")

    height, width = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)

    neighbourhoods = [
        padded[dy : dy + height, dx : dx + width]
        for dy in range(3)
        for dx in range(3)
    ]

    return np.logical_and.reduce(neighbourhoods)


def extract_boundary_mask(mask: np.ndarray) -> np.ndarray:
    """Extract a one-pixel internal boundary."""
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion_8(mask)


def boundary_coordinates(boundary_mask: np.ndarray) -> np.ndarray:
    """Return unordered boundary coordinates in (x, y) order."""
    y, x = np.nonzero(boundary_mask)
    return np.column_stack((x, y)).astype(np.int32)


def _neighbour_index(dx: int, dy: int) -> int:
    try:
        return NEIGHBOURS_8.index((dx, dy))
    except ValueError:
        return 7


def trace_ordered_contour(boundary_mask: np.ndarray) -> np.ndarray:
    """
    Trace one closed boundary using Moore-neighbour tracing.

    Repeated directed edges are used as a robust stopping condition so
    the tracer cannot circle the same contour multiple times.
    """
    boundary = np.asarray(boundary_mask, dtype=bool)

    if boundary.ndim != 2:
        raise ValueError("Boundary mask must be two-dimensional.")

    points_yx = np.argwhere(boundary)

    if len(points_yx) < 3:
        raise ValueError("Boundary contains fewer than three pixels.")

    # Uppermost and then leftmost boundary point.
    order = np.lexsort((points_yx[:, 1], points_yx[:, 0]))
    start_y, start_x = map(int, points_yx[order[0]])

    current = (start_x, start_y)
    backtrack = (start_x - 1, start_y)

    contour: list[tuple[int, int]] = []
    visited_edges: set[
        tuple[tuple[int, int], tuple[int, int]]
    ] = set()

    height, width = boundary.shape
    max_steps = int(boundary.sum()) * 2 + 100

    for _ in range(max_steps):
        contour.append(current)

        cx, cy = current
        bx, by = backtrack

        relative_backtrack = (bx - cx, by - cy)
        start_index = _neighbour_index(*relative_backtrack)

        next_point = None
        next_backtrack = None

        for offset in range(1, 9):
            neighbour_index = (start_index + offset) % 8
            dx, dy = NEIGHBOURS_8[neighbour_index]

            nx = cx + dx
            ny = cy + dy

            if not (0 <= nx < width and 0 <= ny < height):
                continue

            if boundary[ny, nx]:
                previous_index = (neighbour_index - 1) % 8
                pdx, pdy = NEIGHBOURS_8[previous_index]

                next_point = (nx, ny)
                next_backtrack = (cx + pdx, cy + pdy)
                break

        if next_point is None or next_backtrack is None:
            break

        directed_edge = (current, next_point)

        # The same transition means the tracer has completed its cycle.
        if directed_edge in visited_edges:
            break

        visited_edges.add(directed_edge)

        # Normal closure at the starting coordinate.
        if next_point == (start_x, start_y) and len(contour) >= 3:
            break

        current = next_point
        backtrack = next_backtrack

    contour_array = np.asarray(contour, dtype=np.int32)

    if len(contour_array) < 3:
        raise RuntimeError("Failed to trace a valid ordered contour.")

    keep = np.ones(len(contour_array), dtype=bool)
    keep[1:] = np.any(
        contour_array[1:] != contour_array[:-1],
        axis=1,
    )

    contour_array = contour_array[keep]

    unique_ratio = len(np.unique(contour_array, axis=0)) / len(
        contour_array
    )

    if unique_ratio < 0.90:
        raise RuntimeError(
            "Contour tracing repeated too many coordinates: "
            f"unique ratio={unique_ratio:.3f}"
        )

    return contour_array

def resample_closed_contour(
    contour: np.ndarray,
    spacing: float = 2.0,
) -> np.ndarray:
    """Resample a closed contour to approximately uniform point spacing."""
    contour = np.asarray(contour, dtype=np.float64)

    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("Contour must have shape N x 2.")

    if len(contour) < 3:
        raise ValueError("Contour requires at least three points.")

    closed = np.vstack((contour, contour[0]))
    differences = np.diff(closed, axis=0)
    lengths = np.linalg.norm(differences, axis=1)

    valid = lengths > 1e-8

    if not np.any(valid):
        raise ValueError("Contour has zero total length.")

    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total_length = cumulative[-1]

    sample_count = max(3, int(np.ceil(total_length / max(spacing, 0.5))))
    targets = np.linspace(0.0, total_length, sample_count, endpoint=False)

    result = np.zeros((sample_count, 2), dtype=np.float64)

    segment_index = 0

    for index, distance in enumerate(targets):
        while (
            segment_index < len(lengths) - 1
            and cumulative[segment_index + 1] < distance
        ):
            segment_index += 1

        segment_length = lengths[segment_index]

        if segment_length <= 1e-8:
            result[index] = closed[segment_index]
            continue

        alpha = (
            distance - cumulative[segment_index]
        ) / segment_length

        result[index] = (
            closed[segment_index]
            + alpha * differences[segment_index]
        )

    return result


def load_piece_contour(
    image_path: str | Path,
    spacing: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mask, boundary mask and ordered resampled contour."""
    mask = load_mask(image_path)
    boundary = extract_boundary_mask(mask)
    ordered = trace_ordered_contour(boundary)
    resampled = resample_closed_contour(ordered, spacing=spacing)

    return mask, boundary, resampled


def load_piece_boundary(
    image_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mask and unordered boundary mask."""
    mask = load_mask(image_path)
    boundary = extract_boundary_mask(mask)
    return mask, boundary
