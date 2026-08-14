"""Truth-free geometric features calculated from a local piece mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SideFeature:
    side: str
    longest_run: int
    side_length: int
    run_ratio: float
    total_pixels: int
    straightness_score: float


def longest_true_run(values: np.ndarray) -> int:
    """Return the longest consecutive run of True values."""
    values = np.asarray(values, dtype=bool).reshape(-1)

    best = 0
    current = 0

    for value in values:
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0

    return best


def side_band(boundary: np.ndarray, side: str, tolerance: int = 2) -> np.ndarray:
    """
    Return a one-dimensional occupancy vector for a thin band near one side.

    For top/bottom, the vector runs horizontally.
    For left/right, the vector runs vertically.
    """
    boundary = np.asarray(boundary, dtype=bool)

    if boundary.ndim != 2:
        raise ValueError("Boundary mask must be two-dimensional.")

    height, width = boundary.shape
    tolerance = max(1, int(tolerance))

    if side == "top":
        return np.any(boundary[: min(tolerance, height), :], axis=0)

    if side == "bottom":
        return np.any(boundary[max(0, height - tolerance) :, :], axis=0)

    if side == "left":
        return np.any(boundary[:, : min(tolerance, width)], axis=1)

    if side == "right":
        return np.any(boundary[:, max(0, width - tolerance) :], axis=1)

    raise ValueError(f"Unknown side: {side}")


def calculate_side_feature(
    boundary: np.ndarray,
    side: str,
    tolerance: int = 2,
) -> SideFeature:
    occupancy = side_band(boundary, side, tolerance=tolerance)

    longest_run = longest_true_run(occupancy)
    side_length = int(occupancy.size)
    total_pixels = int(np.count_nonzero(occupancy))

    run_ratio = longest_run / max(side_length, 1)
    coverage_ratio = total_pixels / max(side_length, 1)

    # Long uninterrupted runs matter more than scattered side contact.
    straightness_score = float(
        np.clip((0.75 * run_ratio) + (0.25 * coverage_ratio), 0.0, 1.0)
    )

    return SideFeature(
        side=side,
        longest_run=longest_run,
        side_length=side_length,
        run_ratio=float(run_ratio),
        total_pixels=total_pixels,
        straightness_score=straightness_score,
    )


def calculate_all_side_features(
    boundary: np.ndarray,
    tolerance: int = 2,
) -> dict[str, SideFeature]:
    return {
        side: calculate_side_feature(boundary, side, tolerance=tolerance)
        for side in ("top", "right", "bottom", "left")
    }
