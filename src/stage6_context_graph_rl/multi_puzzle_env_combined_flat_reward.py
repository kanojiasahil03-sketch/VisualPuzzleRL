import random
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# from puzzle_env_combined import CutPuzzleEnv
from puzzle_env_combined_flat_reward import CutPuzzleEnv


class MultiPuzzleGymEnv(gym.Env):
    """
    Gymnasium wrapper for the non-privileged combined PPO environment.

    At every reset, one puzzle is selected randomly from the dataset.

    The wrapped environment uses:
        - no-bbox handcrafted candidate scoring
        - frozen ResNet18 visual context
        - combined compatibility probability
        - graph-aware action masking
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset_dir="data/ppo_puzzles/train",
        top_k=66,
        max_steps=90,
        seed=42,
        visual_model_path="models/visual_context_clean_split.pt",
        combined_model_path="models/combined_resnet_no_bbox.pt",
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir)
        self.top_k = top_k
        self.max_steps = max_steps
        self.seed = seed
        self.rng = random.Random(seed)

        self.visual_model_path = visual_model_path
        self.combined_model_path = combined_model_path

        self.puzzle_dirs = sorted(
            [
                path
                for path in self.dataset_dir.iterdir()
                if path.is_dir() and (path / "metadata.json").exists()
            ]
        )

        if not self.puzzle_dirs:
            raise RuntimeError(f"No puzzle folders found in {self.dataset_dir}")

        self.current_env = None
        self.current_puzzle_dir = None

        dummy_env = CutPuzzleEnv(
            puzzle_dir=str(self.puzzle_dirs[0]),
            top_k=self.top_k,
            max_steps=self.max_steps,
            seed=self.seed,
            visual_model_path=self.visual_model_path,
            combined_model_path=self.combined_model_path,
        )

        dummy_obs = dummy_env.reset()
        obs_dim = dummy_obs.shape[0]

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.action_space = spaces.Discrete(self.top_k)

    def _make_env(self, puzzle_dir):
        return CutPuzzleEnv(
            puzzle_dir=str(puzzle_dir),
            top_k=self.top_k,
            max_steps=self.max_steps,
            seed=self.seed,
            visual_model_path=self.visual_model_path,
            combined_model_path=self.combined_model_path,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_puzzle_dir = self.rng.choice(self.puzzle_dirs)
        self.current_env = self._make_env(self.current_puzzle_dir)

        obs = self.current_env.reset()

        info = {
            "action_mask": self.action_masks(),
            "puzzle_dir": str(self.current_puzzle_dir),
        }

        return obs, info

    def step(self, action):
        obs, reward, done, info = self.current_env.step(int(action))

        terminated = done
        truncated = False

        info["action_mask"] = self.action_masks()
        info["puzzle_dir"] = str(self.current_puzzle_dir)

        return obs, reward, terminated, truncated, info

    def action_masks(self):
        return self.current_env.get_action_mask()

    def render(self):
        if self.current_env is not None:
            self.current_env.graph.summary()
