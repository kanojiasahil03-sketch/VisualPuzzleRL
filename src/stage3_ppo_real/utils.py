"""
utils.py

Shared utilities for all three PPO agents.
Pure NumPy + PIL only. Zero OpenCV.

Contains:
    - image loading
    - pixel similarity (reward computation)
    - piece cutting (PIL-based)
    - image rotation (PIL-based)
    - patch extraction
    - reward functions
"""

import numpy as np
from PIL import Image
import os
import glob
import random


# ─────────────────────────────────────────
# Constants
# ─────────────────────────────────────────

PIECE_SIZE = 64    # all piece crops resized to this
REF_SIZE   = 128   # reference and reconstruction resized to this
GRID_W     = 16    # placement grid width
GRID_H     = 16    # placement grid height
N_ROT_BINS = 12    # 360 / 12 = 30° per bin
MAX_PIECES = 100   # maximum pieces supported


# ─────────────────────────────────────────
# Image I/O (PIL only)
# ─────────────────────────────────────────

def load_image(path, size):
    """Load image, resize to (size, size), return uint8 numpy array (H,W,3)."""
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def resize_image(img, size):
    """Resize numpy image to (size, size). PIL, not OpenCV."""
    if isinstance(size, int):
        size = (size, size)
    pil = Image.fromarray(img.astype(np.uint8))
    return np.array(pil.resize(size, Image.BILINEAR), dtype=np.uint8)


def rotate_image(img, angle_deg):
    """
    Rotate image by angle_deg. PIL, not OpenCV.
    Rotation is about image centre. No crop — returns same size.
    """
    pil = Image.fromarray(img.astype(np.uint8))
    rotated = pil.rotate(float(angle_deg), resample=Image.BILINEAR, expand=False)
    return np.array(rotated, dtype=np.uint8)


def find_images(directory):
    """Find all image files in directory. Returns sorted list of paths."""
    exts = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG',
            '*.bmp', '*.BMP', '*.tiff', '*.TIFF']
    paths = []
    for ext in exts:
        paths += glob.glob(os.path.join(directory, ext))
    return sorted(paths)


# ─────────────────────────────────────────
# Patch extraction (pure numpy)
# ─────────────────────────────────────────

def extract_patch(img, cx, cy, size):
    """
    Extract square patch of (size x size) centred at (cx, cy).
    Zero-pads if patch extends outside image bounds.
    Pure numpy — no OpenCV.

    img: (H, W, 3) uint8
    Returns: (size, size, 3) uint8
    """
    H, W = img.shape[:2]
    half  = size // 2
    patch = np.zeros((size, size, 3), dtype=np.uint8)

    src_y1 = max(cy - half, 0)
    src_y2 = min(cy + half, H)
    src_x1 = max(cx - half, 0)
    src_x2 = min(cx + half, W)

    dst_y1 = src_y1 - (cy - half)
    dst_y2 = dst_y1 + (src_y2 - src_y1)
    dst_x1 = src_x1 - (cx - half)
    dst_x2 = dst_x1 + (src_x2 - src_x1)

    patch[dst_y1:dst_y2, dst_x1:dst_x2] = img[src_y1:src_y2, src_x1:src_x2]
    return patch


def grid_to_pixel(gx, gy, img_w, img_h, grid_w=GRID_W, grid_h=GRID_H):
    """Convert grid cell (gx, gy) to pixel bounding box in image."""
    cw = img_w // grid_w
    ch = img_h // grid_h
    x1 = gx * cw
    y1 = gy * ch
    x2 = min(x1 + cw, img_w)
    y2 = min(y1 + ch, img_h)
    return x1, y1, x2, y2


def action_to_grid(action, grid_w=GRID_W):
    """Convert flat action index to (gx, gy) grid coordinates."""
    gx = action % grid_w
    gy = action // grid_w
    return gx, gy


def grid_to_action(gx, gy, grid_w=GRID_W):
    """Convert (gx, gy) to flat action index."""
    return gy * grid_w + gx


# ─────────────────────────────────────────
# Reward functions (pure numpy)
# ─────────────────────────────────────────

def pixel_similarity(img_a, img_b, mask=None):
    """
    Masked exponential MSE similarity.
    Only compares actual piece pixels, ignores grey background.
    Much sharper reward signal for irregular pieces.
    """
    a = img_a.astype(np.float32) / 255.0
    b = img_b.astype(np.float32) / 255.0

    if mask is not None:
        # Only compare piece pixels
        m = mask > 128
        if m.sum() < 10:
            mse = np.mean((a - b) ** 2)
        else:
            mse = np.mean((a[m] - b[m]) ** 2)
    else:
        # Auto-detect grey background (>185 on all channels)
        grey_a = (img_a[:,:,0]>185) & (img_a[:,:,1]>185) & (img_a[:,:,2]>185)
        grey_b = (img_b[:,:,0]>185) & (img_b[:,:,1]>185) & (img_b[:,:,2]>185)
        valid  = ~(grey_a | grey_b)
        if valid.sum() < 10:
            mse = np.mean((a - b) ** 2)
        else:
            mse = np.mean((a[valid] - b[valid]) ** 2)

    return float(np.exp(-mse * 10.0))


def local_consistency(piece, recon, gx, gy, img_w, img_h,
                      grid_w=GRID_W, grid_h=GRID_H):
    """
    Colour continuity between placed piece and neighbouring cells.
    Checks 4-connected neighbours (up, down, left, right).
    Returns scalar in [0, 1].

    Pure numpy. No OpenCV.
    """
    scores = []
    for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        nx, ny = gx + dx, gy + dy
        if not (0 <= nx < grid_w and 0 <= ny < grid_h):
            continue
        x1, y1, x2, y2 = grid_to_pixel(nx, ny, img_w, img_h, grid_w, grid_h)
        neighbour = recon[y1:y2, x1:x2]
        if neighbour.size == 0:
            continue
        neighbour_r = resize_image(neighbour, PIECE_SIZE)
        scores.append(pixel_similarity(piece, neighbour_r))

    return float(np.mean(scores)) if scores else 0.0


def completion_progress(occupancy):
    """
    Fraction of grid cells filled. Scalar in [0, 1].
    Simple metric for overall puzzle progress.
    """
    return float(occupancy.mean())


def compute_reward_ppo3(rotated,ref_patch,recon_patch,prev_best,steps,mask=None):
    sim     = pixel_similarity(rotated,ref_patch,mask=mask)
    consist = pixel_similarity(rotated,recon_patch,mask=mask)
    improve = max(0.0,sim-prev_best)
    reward  = 0.5*sim + 0.1*consist + 0.4*improve - 0.01
    return float(reward), {'pixel_similarity':sim,'local_consistency':consist,'improvement':improve,'steps':steps}

def compute_reward_ppo2(piece, ref_region, recon, occupancy,
                        gx, gy, img_w, img_h):
    """
    Reward for PPO-2 placement agent.

    Components:
        pixel_sim:    how well piece matches reference at chosen location
        consistency:  colour continuity with placed neighbours
        progress:     completion fraction (global progress)
        overlap:      penalty for placing in occupied cell

    Returns: (total_reward, info_dict)
    """
    sim      = pixel_similarity(piece, ref_region)
    consist  = local_consistency(piece, recon, gx, gy, img_w, img_h)
    progress = completion_progress(occupancy)
    overlap  = float(occupancy[gy, gx])

    reward = (
        0.5 * sim
        + 0.2 * consist
        + 0.2 * progress
        - 0.3 * overlap   # strong overlap penalty
        - 0.01            # step penalty
    )

    info = {
        'pixel_similarity':  sim,
        'local_consistency': consist,
        'completion':        progress,
        'overlap_penalty':   overlap,
        'chosen_cell':       (gx, gy),
    }
    return float(reward), info


def compute_reward_ppo1(placement_score, prev_completion, curr_completion):
    """
    Reward for PPO-1 selector agent.

    Components:
        placement_score:  quality of the piece that was placed
        progress_delta:   how much completion improved
        step_penalty:     encourages efficiency

    Returns: (total_reward, info_dict)
    """
    progress_delta = curr_completion - prev_completion

    reward = (
        0.5 * placement_score
        + 0.4 * progress_delta * 10.0   # scaled — each piece = 1/N progress
        - 0.01
    )

    info = {
        'placement_score':  placement_score,
        'progress_delta':   progress_delta,
        'completion':       curr_completion,
    }
    return float(reward), info


# ─────────────────────────────────────────
# Piece cutting (PIL-based, no OpenCV)
# ─────────────────────────────────────────

def cut_pieces_grid(reference, n_pieces, img_size=256):
    """
    Cut reference image into n_pieces using a grid layout.
    Used during training — simulates physically cut puzzle.
    Pure PIL/numpy, no OpenCV.

    Returns list of dicts:
        id:      piece index
        image:   (PIECE_SIZE, PIECE_SIZE, 3) uint8
        gx, gy:  grid position (true location)
        x1,y1,x2,y2: pixel bounds in reference
        true_rot: 0 (no rotation applied yet)
    """
    H, W = reference.shape[:2]
    cols = int(np.ceil(np.sqrt(n_pieces)))
    rows = int(np.ceil(n_pieces / cols))
    cw   = W // cols
    ch   = H // rows

    pieces = []
    for r in range(rows):
        for c in range(cols):
            if len(pieces) >= n_pieces:
                break
            x1 = c * cw
            y1 = r * ch
            x2 = min(x1 + cw, W)
            y2 = min(y1 + ch, H)

            crop = reference[y1:y2, x1:x2]
            img  = resize_image(crop, PIECE_SIZE)

            # Map to GRID_W x GRID_H action grid
            gx = int(c * GRID_W / cols)
            gy = int(r * GRID_H / rows)

            pieces.append({
                'id':       len(pieces),
                'image':    img,
                'gx':       gx,
                'gy':       gy,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'true_rot': 0,
                'placed':   False,
            })

    # Shuffle — agent doesn't know correct order
    random.shuffle(pieces)
    return pieces


def scramble_pieces(pieces, max_rotation_deg=359):
    """
    Apply random rotation to each piece.
    Simulates pieces being scattered with random orientations.
    Agent must discover correct rotation via reward.
    """
    for p in pieces:
        scramble_angle = random.randint(0, max_rotation_deg)
        p['image']        = rotate_image(p['image'], scramble_angle)
        p['scramble_rot'] = scramble_angle
    return pieces
