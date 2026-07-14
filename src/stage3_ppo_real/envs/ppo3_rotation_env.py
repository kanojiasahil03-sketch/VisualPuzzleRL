"""
envs/ppo3_rotation_env.py
PPO-3 Rotation Agent - raw pixels to correct rotation bin.
No OpenCV. No hand-crafted features. Pure RL.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import random, sys, os
from PIL import Image as PILImage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils import (
    load_image, rotate_image, resize_image, extract_patch,
    find_images, compute_reward_ppo3,
    PIECE_SIZE, N_ROT_BINS
)
from puzzle_cutter import cut_image_irregular

MAX_STEPS = N_ROT_BINS * 2


class PPO3RotationEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, image_dir, n_pieces=4, img_size=256):
        super().__init__()
        self.image_dir   = image_dir
        self.n_pieces    = n_pieces
        self.img_size    = img_size
        self.image_paths = find_images(image_dir)
        assert len(self.image_paths) > 0, f"No images in {image_dir}"
        print(f"[PPO3] {len(self.image_paths)} images | n_pieces={n_pieces}")

        obs_dim = PIECE_SIZE * PIECE_SIZE * 3 * 3
        self.observation_space = spaces.Box(0.0, 1.0, (obs_dim,), np.float32)
        self.action_space      = spaces.Discrete(N_ROT_BINS)

        self.reference  = None
        self.recon      = None
        self.piece_orig = None
        self.piece_mask = None
        self.true_cx    = None
        self.true_cy    = None
        self.scramble   = None
        self.best_sim   = 0.0
        self.steps      = 0

    def _build_obs(self, rot_bin):
        angle   = rot_bin * 30.0 + self.scramble
        rotated = resize_image(rotate_image(self.piece_orig, angle), PIECE_SIZE)
        rp      = extract_patch(self.reference, self.true_cx, self.true_cy, PIECE_SIZE)
        cp      = extract_patch(self.recon,     self.true_cx, self.true_cy, PIECE_SIZE)
        obs = np.concatenate([
            rotated.flatten().astype(np.float32) / 255.0,
            rp.flatten().astype(np.float32)      / 255.0,
            cp.flatten().astype(np.float32)      / 255.0,
        ])
        return obs, rotated

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        path     = random.choice(self.image_paths)
        orig     = np.array(PILImage.open(path).convert('RGB'))
        OH, OW   = orig.shape[:2]

        self.reference = load_image(path, self.img_size)
        self.recon     = np.zeros_like(self.reference)

        pieces = cut_image_irregular(path, self.n_pieces)
        p      = random.choice(pieces)

        self.piece_orig = p['image']
        self.piece_mask = p['mask']
        self.true_cx    = int(p['center'][0] * self.img_size / OW)
        self.true_cy    = int(p['center'][1] * self.img_size / OH)
        half            = PIECE_SIZE // 2
        self.true_cx    = max(half, min(self.true_cx, self.img_size - half))
        self.true_cy    = max(half, min(self.true_cy, self.img_size - half))

        self.scramble = random.randint(0, 359)
        self.best_sim = 0.0
        self.steps    = 0

        obs, _ = self._build_obs(0)
        return obs, {}

    def step(self, action):
        self.steps  += 1
        rot_bin      = int(action)
        obs, rotated = self._build_obs(rot_bin)

        rp = extract_patch(self.reference, self.true_cx, self.true_cy, PIECE_SIZE)
        cp = extract_patch(self.recon,     self.true_cx, self.true_cy, PIECE_SIZE)

        reward, info = compute_reward_ppo3(
            rotated, rp, cp, self.best_sim, self.steps,
            mask=self.piece_mask
        )
        self.best_sim     = max(self.best_sim, info['pixel_similarity'])
        info['rot_bin']   = rot_bin
        info['angle_deg'] = rot_bin * 30

        terminated = info['pixel_similarity'] > 0.82
        truncated  = self.steps >= MAX_STEPS
        return obs, reward, terminated, truncated, info
