import numpy as np
import gymnasium as gym
from gymnasium import spaces

from puzzle_env import CutPuzzleEnv


class CutPuzzleGymEnv(gym.Env):
    """
    Gymnasium wrapper for Maskable PPO.

    This connects our simulated irregular cut-piece puzzle environment
    to sb3-contrib MaskablePPO.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        puzzle_dir="data/ppo_puzzles/puzzle_001",
        top_k=66,
        max_steps=80,
        seed=42,
    ):
        super().__init__()

        self.base_env = CutPuzzleEnv(
            puzzle_dir=puzzle_dir,
            top_k=top_k,
            max_steps=max_steps,
            seed=seed,
        )

        dummy_obs = self.base_env.reset()
        obs_dim = dummy_obs.shape[0]

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.action_space = spaces.Discrete(top_k)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        obs = self.base_env.reset()
        info = {"action_mask": self.action_masks()}

        return obs, info

    def step(self, action):
        obs, reward, done, info = self.base_env.step(int(action))

        terminated = done
        truncated = False

        info["action_mask"] = self.action_masks()

        return obs, reward, terminated, truncated, info

    def action_masks(self):
        return self.base_env.get_action_mask()

    def render(self):
        self.base_env.graph.summary()