"""
envs/ppo2_placement_env.py

PPO-2 Placement Agent Environment.
Raw pixels → grid cell (gx, gy). No OpenCV. No hand-crafted features.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils import (
    load_image, rotate_image, resize_image, find_images,
    pixel_similarity, local_consistency, completion_progress,
    compute_reward_ppo2, cut_pieces_grid, scramble_pieces,
    grid_to_pixel, action_to_grid, grid_to_action,
    PIECE_SIZE, REF_SIZE, GRID_W, GRID_H, N_ROT_BINS
)

MAX_STEPS_PER_PIECE = 30


class PPO2PlacementEnv(gym.Env):
    """
    PPO-2: Raw pixels → grid location (0 to GRID_W*GRID_H-1).

    Each episode places all n_pieces one by one.
    Agent sees one piece at a time and finds its grid cell.

    Rotation:
        During PPO-2 training (no PPO-3 loaded): ground truth rotation
        During joint fine-tuning (PPO-3 loaded): PPO-3 predicts rotation
    """

    metadata = {'render_modes': []}

    def __init__(self, image_dir, n_pieces=4, img_size=256, ppo3_model=None):
        super().__init__()
        self.image_dir   = image_dir
        self.n_pieces    = n_pieces
        self.img_size    = img_size
        self.ppo3_model  = ppo3_model

        self.image_paths = find_images(image_dir)
        assert len(self.image_paths) > 0
        print(f"[PPO2] {len(self.image_paths)} images | n_pieces={n_pieces} | ppo3={'yes' if ppo3_model else 'GT'}")

        sz_piece = PIECE_SIZE * PIECE_SIZE * 3
        sz_ref   = REF_SIZE   * REF_SIZE   * 3
        sz_recon = REF_SIZE   * REF_SIZE   * 3
        sz_occ   = GRID_W     * GRID_H
        obs_dim  = sz_piece + sz_ref + sz_recon + sz_occ

        self.observation_space = spaces.Box(0.0, 1.0, (obs_dim,), np.float32)
        self.action_space      = spaces.Discrete(GRID_W * GRID_H)

        self.reference  = None
        self.recon      = None
        self.occupancy  = None
        self.pieces     = None
        self.piece_idx  = 0
        self.steps      = 0
        self.placed     = 0

    def _get_rotation(self, piece):
        """Get rotation for current piece — GT or from PPO-3."""
        if self.ppo3_model is None:
            return 0.0  # ground truth: no scramble applied yet

        # Query PPO-3
        H, W = self.reference.shape[:2]
        cx = (piece['x1'] + piece['x2']) // 2
        cy = (piece['y1'] + piece['y2']) // 2
        ref_patch   = self._epatch(self.reference, cx, cy)
        recon_patch = self._epatch(self.recon,     cx, cy)
        obs3 = np.concatenate([
            piece['image'].flatten().astype(np.float32)   / 255.0,
            ref_patch.flatten().astype(np.float32)        / 255.0,
            recon_patch.flatten().astype(np.float32)      / 255.0,
        ])
        act, _ = self.ppo3_model.predict(obs3[None], deterministic=True)
        return float(int(act[0]) * 30)

    def _epatch(self, img, cx, cy):
        from utils import extract_patch
        return extract_patch(img, cx, cy, PIECE_SIZE)

    def _current_piece_image(self):
        p = self.pieces[self.piece_idx]
        angle = self._get_rotation(p)
        if angle != 0.0:
            img = rotate_image(p['image'], angle)
        else:
            img = p['image']
        return resize_image(img, PIECE_SIZE)

    def _build_obs(self, piece_img):
        ref_r   = resize_image(self.reference, REF_SIZE).astype(np.float32) / 255.0
        recon_r = resize_image(self.recon,     REF_SIZE).astype(np.float32) / 255.0
        return np.concatenate([
            piece_img.flatten().astype(np.float32) / 255.0,
            ref_r.flatten(),
            recon_r.flatten(),
            self.occupancy.flatten(),
        ])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        path = random.choice(self.image_paths)
        self.reference = load_image(path, self.img_size)
        self.recon     = np.zeros_like(self.reference)
        self.occupancy = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.pieces    = cut_pieces_grid(self.reference, self.n_pieces, self.img_size)
        self.piece_idx = 0
        self.steps     = 0
        self.placed    = 0

        piece_img = self._current_piece_image()
        return self._build_obs(piece_img), {}

    def step(self, action):
        self.steps += 1
        gx, gy = action_to_grid(int(action))
        piece_img = self._current_piece_image()
        H, W = self.reference.shape[:2]

        x1, y1, x2, y2 = grid_to_pixel(gx, gy, W, H)
        ref_region = resize_image(self.reference[y1:y2, x1:x2], PIECE_SIZE)

        reward, info = compute_reward_ppo2(
            piece_img, ref_region, self.recon,
            self.occupancy, gx, gy, W, H
        )

        p = self.pieces[self.piece_idx]
        info['true_cell'] = (p['gx'], p['gy'])
        info['correct']   = (gx == p['gx'] and gy == p['gy'])

        # Place if good enough
        if info['pixel_similarity'] > 0.35 and self.occupancy[gy, gx] < 0.5:
            self.recon[y1:y2, x1:x2] = resize_image(piece_img, (x2-x1, y2-y1))
            self.occupancy[gy, gx]   = 1.0
            self.placed += 1
            piece_done = True
        else:
            piece_done = (self.steps % MAX_STEPS_PER_PIECE == 0)

        if piece_done and self.piece_idx < len(self.pieces) - 1:
            self.piece_idx += 1

        terminated = self.placed >= self.n_pieces
        truncated  = self.steps  >= MAX_STEPS_PER_PIECE * self.n_pieces

        piece_img = self._current_piece_image()
        obs = self._build_obs(piece_img)
        info['placed'] = self.placed
        info['total']  = self.n_pieces

        return obs, reward, terminated, truncated, info
