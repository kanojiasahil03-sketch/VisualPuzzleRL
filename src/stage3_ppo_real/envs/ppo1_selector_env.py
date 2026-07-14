"""
envs/ppo1_selector_env.py

PPO-1 Selector Agent Environment.
Raw pixels → which piece to place next. No OpenCV. No hand-crafted features.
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
    pixel_similarity, completion_progress, compute_reward_ppo1,
    cut_pieces_grid, grid_to_pixel, action_to_grid,
    PIECE_SIZE, REF_SIZE, GRID_W, GRID_H, MAX_PIECES
)


class PPO1SelectorEnv(gym.Env):
    """
    PPO-1: Raw pixels → which piece to place next (0 to n_pieces-1).

    Sees all unplaced pieces simultaneously.
    Must decide optimal ordering for downstream placement.
    Gets reward based on how well PPO-2+PPO-3 place the chosen piece.

    Without PPO-2/PPO-3 loaded: uses ground truth placement as proxy.
    With PPO-2/PPO-3 loaded: full pipeline, realistic reward signal.
    """

    metadata = {'render_modes': []}

    def __init__(self, image_dir, n_pieces=4, img_size=256,
                 ppo2_model=None, ppo3_model=None):
        super().__init__()
        self.image_dir  = image_dir
        self.n_pieces   = n_pieces
        self.img_size   = img_size
        self.ppo2_model = ppo2_model
        self.ppo3_model = ppo3_model

        self.image_paths = find_images(image_dir)
        assert len(self.image_paths) > 0
        print(f"[PPO1] {len(self.image_paths)} images | n_pieces={n_pieces} | "
              f"ppo2={'yes' if ppo2_model else 'GT'} ppo3={'yes' if ppo3_model else 'GT'}")

        sz_pieces = MAX_PIECES * PIECE_SIZE * PIECE_SIZE * 3
        sz_ref    = REF_SIZE * REF_SIZE * 3
        sz_recon  = REF_SIZE * REF_SIZE * 3
        obs_dim   = sz_pieces + sz_ref + sz_recon

        self.observation_space = spaces.Box(0.0, 1.0, (obs_dim,), np.float32)
        self.action_space      = spaces.Discrete(MAX_PIECES)

        self.reference = None
        self.recon     = None
        self.occupancy = None
        self.pieces    = None
        self.steps     = 0

    def _build_obs(self):
        pieces_obs = np.zeros(
            (MAX_PIECES, PIECE_SIZE, PIECE_SIZE, 3), dtype=np.float32
        )
        for p in self.pieces:
            if not p['placed']:
                pieces_obs[p['id']] = p['image'].astype(np.float32) / 255.0

        ref_r   = resize_image(self.reference, REF_SIZE).astype(np.float32) / 255.0
        recon_r = resize_image(self.recon,     REF_SIZE).astype(np.float32) / 255.0

        return np.concatenate([
            pieces_obs.flatten(),
            ref_r.flatten(),
            recon_r.flatten(),
        ])

    def _attempt_placement(self, piece):
        """
        Try to place piece using PPO-2+PPO-3 (or GT fallback).
        Returns placement score in [0,1].
        """
        if self.ppo2_model is None:
            return self._gt_placement(piece)

        # Get rotation from PPO-3
        if self.ppo3_model is not None:
            H, W = self.reference.shape[:2]
            cx = (piece['x1'] + piece['x2']) // 2
            cy = (piece['y1'] + piece['y2']) // 2
            from utils import extract_patch
            ref_patch   = extract_patch(self.reference, cx, cy, PIECE_SIZE)
            recon_patch = extract_patch(self.recon,     cx, cy, PIECE_SIZE)
            obs3 = np.concatenate([
                piece['image'].flatten().astype(np.float32) / 255.0,
                ref_patch.flatten().astype(np.float32)      / 255.0,
                recon_patch.flatten().astype(np.float32)    / 255.0,
            ])
            act3, _ = self.ppo3_model.predict(obs3[None], deterministic=True)
            angle = float(int(act3[0]) * 30)
            piece_img = rotate_image(piece['image'], angle)
            piece_img = resize_image(piece_img, PIECE_SIZE)
        else:
            piece_img = piece['image']

        # Get position from PPO-2
        ref_r   = resize_image(self.reference, REF_SIZE).astype(np.float32) / 255.0
        recon_r = resize_image(self.recon,     REF_SIZE).astype(np.float32) / 255.0
        obs2 = np.concatenate([
            piece_img.flatten().astype(np.float32) / 255.0,
            ref_r.flatten(),
            recon_r.flatten(),
            self.occupancy.flatten(),
        ])
        act2, _ = self.ppo2_model.predict(obs2[None], deterministic=True)
        gx, gy  = action_to_grid(int(act2[0]))

        H, W = self.reference.shape[:2]
        x1, y1, x2, y2 = grid_to_pixel(gx, gy, W, H)
        ref_region = resize_image(self.reference[y1:y2, x1:x2], PIECE_SIZE)
        score = pixel_similarity(piece_img, ref_region)

        if score > 0.35 and self.occupancy[gy, gx] < 0.5:
            self.recon[y1:y2, x1:x2] = resize_image(piece_img, (x2-x1, y2-y1))
            self.occupancy[gy, gx]   = 1.0
            piece['placed'] = True

        return score

    def _gt_placement(self, piece):
        """Ground truth placement — used when PPO-2 not loaded yet."""
        H, W = self.reference.shape[:2]
        x1,y1,x2,y2 = piece['x1'],piece['y1'],piece['x2'],piece['y2']
        ref_region = resize_image(self.reference[y1:y2, x1:x2], PIECE_SIZE)
        score = pixel_similarity(piece['image'], ref_region)
        if score > 0.3:
            self.recon[y1:y2, x1:x2] = resize_image(piece['image'], (x2-x1,y2-y1))
            gx, gy = piece['gx'], piece['gy']
            self.occupancy[gy, gx] = 1.0
            piece['placed'] = True
        return score

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        path = random.choice(self.image_paths)
        self.reference = load_image(path, self.img_size)
        self.recon     = np.zeros_like(self.reference)
        self.occupancy = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        self.pieces    = cut_pieces_grid(self.reference, self.n_pieces, self.img_size)
        self.steps     = 0
        return self._build_obs(), {}

    def step(self, action):
        self.steps += 1
        piece_idx = int(action) % len(self.pieces)
        piece = self.pieces[piece_idx]

        prev_completion = completion_progress(self.occupancy)

        if piece['placed']:
            obs = self._build_obs()
            return obs, -0.3, False, self.steps >= MAX_PIECES * 3, {
                'error': 'already_placed',
                'completion': prev_completion,
            }

        score = self._attempt_placement(piece)
        curr_completion = completion_progress(self.occupancy)

        reward, info = compute_reward_ppo1(score, prev_completion, curr_completion)
        info['chosen_piece'] = piece_idx
        info['placed'] = sum(p['placed'] for p in self.pieces)
        info['total']  = self.n_pieces

        terminated = info['placed'] >= self.n_pieces
        truncated  = self.steps >= MAX_PIECES * 3

        return self._build_obs(), reward, terminated, truncated, info
