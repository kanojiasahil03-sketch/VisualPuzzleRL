from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass
class SnapResult:
    dx: int
    dy: int
    direction: str

    score: float

    contact_pixels: float
    near_contact_pixels: float
    overlap_pixels: float

    contact_fraction: float


def load_alpha_mask(
    image_path: str | Path,
) -> np.ndarray:
    """
    Return binary mask from RGBA alpha channel.
    """

    with Image.open(image_path) as image:
        rgba = np.asarray(image.convert("RGBA"))

    alpha = rgba[:, :, 3]

    return (alpha > 0).astype(np.float32)


def boundary_pixel_count(
    mask: np.ndarray,
) -> int:

    kernel = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    mask_u8 = mask.astype(np.uint8)

    eroded = cv2.erode(
        mask_u8,
        kernel,
        iterations=1,
    )

    boundary = mask_u8 - eroded

    return int(boundary.sum())


def snap_masks(
    parent_mask: np.ndarray,
    child_mask: np.ndarray,
    direction: str,
    max_overlap_pixels: float = 0.5,
) -> SnapResult:
    """
    Find the best translation of child relative to parent.

    parent top-left is treated as (0,0).

    Returns child top-left displacement:

        child_x = parent_x + dx
        child_y = parent_y + dy

    Ground truth is not used.
    """

    direction = direction.upper()

    if direction not in {
        "LEFT",
        "RIGHT",
        "UP",
        "DOWN",
    }:
        raise ValueError(f"Invalid direction: {direction}")

    parent_mask = (parent_mask > 0).astype(np.float32)

    child_mask = (child_mask > 0).astype(np.float32)

    hp, wp = parent_mask.shape
    hc, wc = child_mask.shape

    # --------------------------------------------------
    # Large temporary canvas.
    #
    # Child can slide completely around parent.
    # --------------------------------------------------

    margin = 10

    canvas_h = hp + 2 * hc + 2 * margin

    canvas_w = wp + 2 * wc + 2 * margin

    parent_x = wc + margin

    parent_y = hc + margin

    canvas_parent = np.zeros(
        (canvas_h, canvas_w),
        dtype=np.float32,
    )

    canvas_parent[
        parent_y : parent_y + hp,
        parent_x : parent_x + wp,
    ] = parent_mask

    # --------------------------------------------------
    # Boundary rings around parent.
    #
    # ring_1 = directly beside the parent
    # ring_2 = slightly farther away
    # --------------------------------------------------

    parent_u8 = (canvas_parent > 0).astype(np.uint8)

    kernel_3 = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    kernel_5 = np.ones(
        (5, 5),
        dtype=np.uint8,
    )

    dilated_1 = cv2.dilate(
        parent_u8,
        kernel_3,
        iterations=1,
    )

    dilated_2 = cv2.dilate(
        parent_u8,
        kernel_5,
        iterations=1,
    )

    ring_1 = (dilated_1 - parent_u8).astype(np.float32)

    ring_2 = (dilated_2 - dilated_1).astype(np.float32)

    # --------------------------------------------------
    # Evaluate every possible child translation using
    # fast cross-correlation.
    # --------------------------------------------------

    overlap_map = cv2.matchTemplate(
        canvas_parent,
        child_mask,
        cv2.TM_CCORR,
    )

    contact_map = cv2.matchTemplate(
        ring_1,
        child_mask,
        cv2.TM_CCORR,
    )

    near_contact_map = cv2.matchTemplate(
        ring_2,
        child_mask,
        cv2.TM_CCORR,
    )

    rows, cols = overlap_map.shape

    y_positions, x_positions = np.indices((rows, cols))

    # --------------------------------------------------
    # Convert each candidate location to centre
    # displacement.
    # --------------------------------------------------

    parent_cx = parent_x + wp / 2.0

    parent_cy = parent_y + hp / 2.0

    child_cx = x_positions + wc / 2.0

    child_cy = y_positions + hc / 2.0

    delta_x = child_cx - parent_cx

    delta_y = child_cy - parent_cy

    abs_x = np.abs(delta_x)

    abs_y = np.abs(delta_y)

    # Same cardinal-direction rule used by our
    # placement visualizer.
    if direction == "LEFT":

        direction_mask = (delta_x < 0) & (abs_x >= abs_y)

    elif direction == "RIGHT":

        direction_mask = (delta_x > 0) & (abs_x >= abs_y)

    elif direction == "UP":

        direction_mask = (delta_y < 0) & (abs_y > abs_x)

    else:  # DOWN

        direction_mask = (delta_y > 0) & (abs_y > abs_x)

    no_overlap = overlap_map <= max_overlap_pixels

    valid = direction_mask & no_overlap

    if not np.any(valid):
        raise RuntimeError("No valid non-overlapping " f"{direction} placement found.")

    # --------------------------------------------------
    # Score:
    #
    # strongest preference:
    #     immediate boundary contact
    #
    # secondary:
    #     near-boundary contact
    #
    # overlap is already rejected.
    # --------------------------------------------------

    score_map = 4.0 * contact_map + 1.0 * near_contact_map

    score_map = np.where(
        valid,
        score_map,
        -np.inf,
    )

    best_flat_index = int(np.argmax(score_map))

    best_y, best_x = np.unravel_index(
        best_flat_index,
        score_map.shape,
    )

    best_contact = float(
        contact_map[
            best_y,
            best_x,
        ]
    )

    best_near = float(
        near_contact_map[
            best_y,
            best_x,
        ]
    )

    best_overlap = float(
        overlap_map[
            best_y,
            best_x,
        ]
    )

    # Convert from temporary-canvas location
    # to child displacement relative to parent.
    dx = int(best_x - parent_x)

    dy = int(best_y - parent_y)

    child_boundary = max(
        boundary_pixel_count(child_mask),
        1,
    )

    contact_fraction = best_contact / child_boundary

    return SnapResult(
        dx=dx,
        dy=dy,
        direction=direction,
        score=float(
            score_map[
                best_y,
                best_x,
            ]
        ),
        contact_pixels=best_contact,
        near_contact_pixels=best_near,
        overlap_pixels=best_overlap,
        contact_fraction=float(contact_fraction),
    )


def snap_piece_pair(
    parent_path: str | Path,
    child_path: str | Path,
    direction: str,
) -> SnapResult:

    parent_mask = load_alpha_mask(parent_path)

    child_mask = load_alpha_mask(child_path)

    return snap_masks(
        parent_mask=parent_mask,
        child_mask=child_mask,
        direction=direction,
    )
