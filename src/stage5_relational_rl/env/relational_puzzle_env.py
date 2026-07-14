"""
Relational Puzzle Assembly Environment — Stage 5.

Core idea: The agent builds a puzzle by connecting pieces to already-placed pieces,
rather than predicting absolute grid coordinates.

Action: (piece_to_place, anchor_piece, anchor_side, rotation)
    - piece_to_place:  which unplaced piece to add
    - anchor_piece:    which placed piece to connect to
    - anchor_side:     which side of the anchor (T/R/B/L)
    - rotation:        rotation to apply to the new piece (0°/90°/180°/270°)

State: Flattened vector containing:
    - piece embeddings        (N × piece_dim)
    - edge embeddings         (N × 4 × edge_dim)
    - placement status        (N,)
    - assembly positions      (N × 2)
    - applied rotations       (N,)
    - adjacency matrix        (N × N)
    - normalised step count   (1,)

Reward:
    1. Edge match:   +1.0 for correct neighbour, −0.5 for wrong
    2. Component:    +0.3 for keeping the assembly connected
    3. Completion:   +5.0 bonus when all pieces are placed correctly

Action masking:
    Uses Discrete(N × N × 4 × 4) with per-action masking.
    Only valid (piece, anchor, side, rotation) tuples are unmasked.
    The first piece is auto-placed at (0,0) during reset.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

from .puzzle_generator import (
    SyntheticPuzzle, PuzzleData,
    TOP, RIGHT, BOTTOM, LEFT, OPPOSITE, SIDE_DELTA, SIDE_NAMES,
)


class RelationalPuzzleEnv(gym.Env):
    """
    Gymnasium environment for relational jigsaw puzzle assembly.

    Compatible with sb3-contrib MaskablePPO via the action_masks() method.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        grid_rows: int = 2,
        grid_cols: int = 2,
        piece_embed_dim: int = 32,
        edge_embed_dim: int = 16,
        max_steps_factor: int = 3,
        seed: Optional[int] = None,
        new_puzzle_each_reset: bool = True,
    ):
        super().__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.num_pieces = grid_rows * grid_cols
        self.piece_embed_dim = piece_embed_dim
        self.edge_embed_dim = edge_embed_dim
        self.max_steps = self.num_pieces * max_steps_factor
        self.new_puzzle_each_reset = new_puzzle_each_reset

        N = self.num_pieces
        self.N = N

        # --- Action space ---
        # Discrete(N * N * 4 * 4) — fully enumerated for precise masking
        self.total_actions = N * N * 4 * 4
        self.action_space = spaces.Discrete(self.total_actions)

        # --- Observation space ---
        # Flattened: piece_emb + edge_emb + is_placed + asm_row + asm_col + rotation + adj + step
        obs_size = (
            N * piece_embed_dim         # piece embeddings
            + N * 4 * edge_embed_dim    # edge embeddings
            + N                          # is_placed (0/1)
            + N                          # assembly row (normalised)
            + N                          # assembly col (normalised)
            + N                          # rotation (normalised 0-1)
            + N * N                      # adjacency matrix
            + 1                          # normalised step count
        )
        self.obs_size = obs_size
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_size,), dtype=np.float32
        )

        # --- Generator ---
        self.generator = SyntheticPuzzle(
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            piece_embed_dim=piece_embed_dim,
            edge_embed_dim=edge_embed_dim,
            seed=seed,
        )
        self.puzzle_data: Optional[PuzzleData] = None

        # --- Assembly state (set in reset) ---
        self.is_placed = np.zeros(N, dtype=bool)
        self.assembly_pos = np.full((N, 2), -1, dtype=np.int32)   # (row, col)
        self.applied_rotation = np.full(N, -1, dtype=np.int32)
        self.adjacency = np.zeros((N, N), dtype=np.float32)
        self.occupied_positions: Dict[Tuple[int, int], int] = {}
        self.step_count = 0
        self.num_correct = 0

    # ------------------------------------------------------------------
    # Action encoding / decoding
    # ------------------------------------------------------------------

    def encode_action(self, piece: int, anchor: int, side: int, rotation: int) -> int:
        return ((piece * self.N + anchor) * 4 + side) * 4 + rotation

    def decode_action(self, action: int) -> Tuple[int, int, int, int]:
        rotation = action % 4
        action //= 4
        side = action % 4
        action //= 4
        anchor = action % self.N
        action //= self.N
        piece = action
        return piece, anchor, side, rotation

    # ------------------------------------------------------------------
    # Edge rotation logic
    # ------------------------------------------------------------------

    @staticmethod
    def rotated_side(original_side: int, rotation: int) -> int:
        """
        After rotating a piece by `rotation` × 90° clockwise,
        which original edge now faces `original_side`?

        Example: piece rotated 90° CW — what was on the LEFT now faces TOP.
        So rotated_side(TOP, 1) = LEFT  (the left edge is now on top).
        """
        return (original_side - rotation) % 4

    def get_facing_edge(self, piece_idx: int, side: int, rotation: int) -> np.ndarray:
        """
        Get the edge embedding of `piece_idx` that faces `side` after rotation.
        """
        original = self.rotated_side(side, rotation)
        return self.puzzle_data.edge_embeddings[piece_idx, original]

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        N = self.N
        data = self.puzzle_data

        parts = []
        # 1. Piece embeddings (N × piece_dim)
        parts.append(data.piece_embeddings.flatten())

        # 2. Edge embeddings (N × 4 × edge_dim)
        parts.append(data.edge_embeddings.reshape(N, -1).flatten())

        # 3. Placement status
        parts.append(self.is_placed.astype(np.float32))

        # 4-5. Assembly positions (normalised by grid size, -1 if not placed)
        asm_row = np.where(
            self.is_placed,
            self.assembly_pos[:, 0] / max(self.grid_rows - 1, 1),
            -1.0,
        ).astype(np.float32)
        asm_col = np.where(
            self.is_placed,
            self.assembly_pos[:, 1] / max(self.grid_cols - 1, 1),
            -1.0,
        ).astype(np.float32)
        parts.append(asm_row)
        parts.append(asm_col)

        # 6. Applied rotation (normalised to [0, 0.75])
        rot_norm = np.where(
            self.is_placed,
            self.applied_rotation / 4.0,
            -1.0,
        ).astype(np.float32)
        parts.append(rot_norm)

        # 7. Adjacency matrix
        parts.append(self.adjacency.flatten())

        # 8. Step count normalised
        parts.append(np.array([self.step_count / self.max_steps], dtype=np.float32))

        return np.concatenate(parts)

    # ------------------------------------------------------------------
    # Action masking
    # ------------------------------------------------------------------

    def action_masks(self) -> np.ndarray:
        """
        Returns a boolean mask of shape (total_actions,).
        True = valid action.

        A (piece, anchor, side, rotation) tuple is valid iff:
          1. piece is NOT placed
          2. anchor IS placed
          3. anchor's side is not already occupied by another piece
          4. The target position is not already occupied
        """
        N = self.N
        mask = np.zeros(self.total_actions, dtype=bool)

        # Precompute which sides of each placed piece are free
        placed_free_sides: Dict[int, list] = {}
        for a in range(N):
            if not self.is_placed[a]:
                continue
            ar, ac = self.assembly_pos[a]
            free = []
            for side in range(4):
                dr, dc = SIDE_DELTA[side]
                target = (ar + dr, ac + dc)
                if target not in self.occupied_positions:
                    free.append(side)
            if free:
                placed_free_sides[a] = free

        # Build mask
        for p in range(N):
            if self.is_placed[p]:
                continue  # piece must be unplaced
            for a, free_sides in placed_free_sides.items():
                for side in free_sides:
                    for rot in range(4):
                        action_id = self.encode_action(p, a, side, rot)
                        mask[action_id] = True

        return mask

    # ------------------------------------------------------------------
    # Reward helpers
    # ------------------------------------------------------------------

    def _check_correct_placement(
        self, piece: int, anchor: int, side: int, rotation: int,
        target_pos: Tuple[int, int],
    ) -> Tuple[bool, float]:
        """
        Check if placing `piece` next to `anchor` on `side` with `rotation` is correct.

        Returns:
            is_correct: bool — true if piece is the correct neighbour
            edge_sim:   float — cosine similarity of touching edges
        """
        data = self.puzzle_data

        # Ground truth: is `piece` actually the neighbour of `anchor` on this side?
        is_correct_neighbour = bool(data.true_adjacency[anchor, piece, side])

        # Also check rotation: correct rotation is 0 (canonical orientation)
        is_correct = is_correct_neighbour and (rotation == 0)

        # Edge similarity (what the agent would learn to use)
        anchor_rot = self.applied_rotation[anchor]
        anchor_edge = self.get_facing_edge(anchor, side, anchor_rot)
        opp_side = OPPOSITE[side]
        piece_edge = self.get_facing_edge(piece, opp_side, rotation)
        edge_sim = float(np.dot(anchor_edge, piece_edge))

        return is_correct, edge_sim

    # ------------------------------------------------------------------
    # Core env methods
    # ------------------------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        # Generate puzzle
        if self.new_puzzle_each_reset or self.puzzle_data is None:
            if seed is not None:
                self.generator.rng = np.random.RandomState(seed)
            self.puzzle_data = self.generator.generate()

        N = self.N

        # Reset assembly state
        self.is_placed = np.zeros(N, dtype=bool)
        self.assembly_pos = np.full((N, 2), -1, dtype=np.int32)
        self.applied_rotation = np.full(N, -1, dtype=np.int32)
        self.adjacency = np.zeros((N, N), dtype=np.float32)
        self.occupied_positions = {}
        self.step_count = 0
        self.num_correct = 0

        # Auto-place piece 0 at (0,0) with rotation 0
        self._place_piece(0, 0, 0, rotation=0, is_auto=True)

        obs = self._get_obs()
        info = {"num_placed": 1, "num_correct": 1, "auto_placed": True}
        return obs, info

    def _place_piece(
        self, piece: int, row: int, col: int, rotation: int, is_auto: bool = False
    ):
        """Place a piece at (row, col) with given rotation and update graph."""
        self.is_placed[piece] = True
        self.assembly_pos[piece] = [row, col]
        self.applied_rotation[piece] = rotation
        self.occupied_positions[(row, col)] = piece

        # Update adjacency: connect to any placed neighbours
        for side in range(4):
            dr, dc = SIDE_DELTA[side]
            nr, nc = row + dr, col + dc
            if (nr, nc) in self.occupied_positions:
                neighbour = self.occupied_positions[(nr, nc)]
                self.adjacency[piece, neighbour] = 1.0
                self.adjacency[neighbour, piece] = 1.0

        # Track correctness
        true_r, true_c = self.puzzle_data.true_positions[piece]
        if row == true_r and col == true_c and rotation == 0:
            self.num_correct += 1

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        piece, anchor, side, rotation = self.decode_action(action)

        self.step_count += 1
        info: Dict[str, Any] = {
            "action": {"piece": piece, "anchor": anchor,
                       "side": SIDE_NAMES[side], "rotation": rotation * 90},
        }

        # --- Validate action ---
        valid = True
        reason = ""

        if self.is_placed[piece]:
            valid = False
            reason = "piece_already_placed"
        elif not self.is_placed[anchor]:
            valid = False
            reason = "anchor_not_placed"
        else:
            ar, ac = self.assembly_pos[anchor]
            dr, dc = SIDE_DELTA[side]
            target = (ar + dr, ac + dc)
            if target in self.occupied_positions:
                valid = False
                reason = "position_occupied"

        # --- Invalid action: small penalty, no state change ---
        if not valid:
            info["valid"] = False
            info["reason"] = reason
            obs = self._get_obs()
            truncated = self.step_count >= self.max_steps
            return obs, -0.1, False, truncated, info

        # --- Valid action: place piece ---
        tr, tc = target
        is_correct, edge_sim = self._check_correct_placement(
            piece, anchor, side, rotation, target
        )
        self._place_piece(piece, tr, tc, rotation)

        # --- Reward ---
        reward = 0.0

        # 1. Edge match reward
        if is_correct:
            reward += 1.0
            info["edge_match"] = "correct"
        else:
            reward -= 0.5
            info["edge_match"] = "wrong"

        # 2. Connected component (always connected by construction since
        #    we connect to an anchor — give small bonus)
        reward += 0.3

        # 3. Completion bonus
        num_placed = int(self.is_placed.sum())
        terminated = num_placed == self.N
        if terminated:
            # Bonus scaled by accuracy
            accuracy = self.num_correct / self.N
            reward += 5.0 * accuracy
            info["final_accuracy"] = accuracy

        truncated = (not terminated) and (self.step_count >= self.max_steps)

        info["valid"] = True
        info["is_correct"] = is_correct
        info["edge_similarity"] = edge_sim
        info["num_placed"] = num_placed
        info["num_correct"] = self.num_correct

        obs = self._get_obs()
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self):
        """Text-based rendering of current assembly state."""
        N = self.N
        if not any(self.is_placed):
            print("[empty board]")
            return

        rows = [self.assembly_pos[i, 0] for i in range(N) if self.is_placed[i]]
        cols = [self.assembly_pos[i, 1] for i in range(N) if self.is_placed[i]]
        min_r, max_r = min(rows), max(rows)
        min_c, max_c = min(cols), max(cols)

        grid = {}
        for i in range(N):
            if self.is_placed[i]:
                r, c = self.assembly_pos[i]
                true_r, true_c = self.puzzle_data.true_positions[i]
                correct = (r == true_r and c == true_c and self.applied_rotation[i] == 0)
                grid[(r, c)] = (i, correct)

        print(f"\n--- Assembly (step {self.step_count}) ---")
        for r in range(min_r, max_r + 1):
            row_str = ""
            for c in range(min_c, max_c + 1):
                if (r, c) in grid:
                    idx, correct = grid[(r, c)]
                    marker = "✓" if correct else "✗"
                    row_str += f"[{idx}{marker}] "
                else:
                    row_str += "[  ] "
            print(row_str)
        print(f"Placed: {int(self.is_placed.sum())}/{N}  "
              f"Correct: {self.num_correct}/{N}")
        print()


# ------------------------------------------------------------------
# Quick self-test
# ------------------------------------------------------------------

if __name__ == "__main__":
    env = RelationalPuzzleEnv(grid_rows=2, grid_cols=2, seed=42)
    obs, info = env.reset()
    print(f"Obs shape: {obs.shape}  (expected: {env.obs_size})")
    print(f"Action space: {env.action_space}")
    print(f"Total actions: {env.total_actions}")

    mask = env.action_masks()
    valid_actions = np.where(mask)[0]
    print(f"Valid actions after auto-place: {len(valid_actions)}")

    env.render()

    # Take a few random valid actions
    for step in range(3):
        mask = env.action_masks()
        valid = np.where(mask)[0]
        if len(valid) == 0:
            print("No valid actions — episode should be done")
            break
        action = np.random.choice(valid)
        p, a, s, r = env.decode_action(action)
        print(f"Step {step+1}: place piece {p} → anchor {a} side {SIDE_NAMES[s]} rot {r*90}°")
        obs, reward, term, trunc, info = env.step(action)
        print(f"  reward={reward:.2f}  correct={info.get('is_correct')}  "
              f"placed={info.get('num_placed')}")
        env.render()
        if term:
            print("Puzzle complete!")
            break
