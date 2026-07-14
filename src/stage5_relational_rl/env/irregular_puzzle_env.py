"""
Irregular Puzzle Assembly Environment — Stage 5.

Designed for scissor-cut / irregular jigsaw pieces where:
  - Each piece has a VARIABLE number of edges (3-8+)
  - There is NO fixed grid
  - Rotation is IMPLICIT (determined by edge alignment)
  - Assembly is purely graph-based

Action: (piece_to_place, anchor_piece, anchor_edge, piece_edge)
    - piece_to_place:  which unplaced piece to add
    - anchor_piece:    which placed piece to connect to
    - anchor_edge:     which edge of the anchor to use
    - piece_edge:      which edge of the new piece to align

State: Flattened vector containing:
    - piece embeddings        (N × piece_dim)
    - edge embeddings         (N × max_edges × edge_dim)
    - num_edges per piece     (N,)
    - placement status        (N,)
    - edge connection status  (N × max_edges)
    - assembly adjacency      (N × N)
    - normalised step count   (1,)

Reward:
    1. Edge match:   +1.0 for correct, −0.5 for wrong
    2. Bonus connections: +0.5 for each auto-connected edge
    3. Completion:   +5.0 when all pieces placed with correct connections
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

from .irregular_puzzle_generator import IrregularPuzzleGenerator, IrregularPuzzleData


class IrregularPuzzleEnv(gym.Env):
    """
    Gymnasium environment for irregular jigsaw puzzle assembly.

    Compatible with sb3-contrib MaskablePPO via action_masks().
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_pieces: int = 9,
        piece_embed_dim: int = 32,
        edge_embed_dim: int = 16,
        max_steps_factor: int = 3,
        seed: Optional[int] = None,
        new_puzzle_each_reset: bool = True,
    ):
        super().__init__()
        self.num_pieces = num_pieces
        self.N = num_pieces
        self.piece_embed_dim = piece_embed_dim
        self.edge_embed_dim = edge_embed_dim
        self.max_steps = num_pieces * max_steps_factor
        self.new_puzzle_each_reset = new_puzzle_each_reset

        # Fixed max_edges — observation shape must never change between resets.
        # 8 is a safe upper bound for Delaunay on 9-25 piece puzzles.
        self.max_edges = 8

        # Generator
        self.generator = IrregularPuzzleGenerator(
            num_pieces=num_pieces,
            piece_embed_dim=piece_embed_dim,
            edge_embed_dim=edge_embed_dim,
            seed=seed,
            max_edges=self.max_edges,
        )
        self.puzzle_data: Optional[IrregularPuzzleData] = None

        N = self.N
        M = self.max_edges

        # --- Action space ---
        # Discrete(N × N × max_edges × max_edges)
        self.total_actions = N * N * M * M
        self.action_space = spaces.Discrete(self.total_actions)

        # --- Observation space ---
        obs_size = (
            N * piece_embed_dim           # piece embeddings
            + N * M * edge_embed_dim      # edge embeddings (padded)
            + N                            # num_edges (normalised)
            + N                            # is_placed
            + N * M                        # edge_connected (per edge)
            + N * N                        # assembly adjacency
            + 1                            # step normalised
        )
        self.obs_size = obs_size
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_size,), dtype=np.float32
        )

        # --- Assembly state ---
        self.is_placed = np.zeros(N, dtype=bool)
        self.edge_connected = np.zeros((N, M), dtype=bool)
        self.assembly_adj = np.zeros((N, N), dtype=np.float32)
        self.step_count = 0
        self.num_correct_connections = 0
        self.total_connections = 0

    # ------------------------------------------------------------------
    # Action encoding / decoding
    # ------------------------------------------------------------------

    def encode_action(self, piece: int, anchor: int,
                      anchor_edge: int, piece_edge: int) -> int:
        M = self.max_edges
        return ((piece * self.N + anchor) * M + anchor_edge) * M + piece_edge

    def decode_action(self, action: int) -> Tuple[int, int, int, int]:
        M = self.max_edges
        piece_edge = action % M
        action //= M
        anchor_edge = action % M
        action //= M
        anchor = action % self.N
        action //= self.N
        piece = action
        return piece, anchor, anchor_edge, piece_edge

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        N = self.N
        M = self.max_edges
        data = self.puzzle_data

        parts = []
        # 1. Piece embeddings
        parts.append(data.piece_embeddings.flatten())

        # 2. Edge embeddings (already padded with zeros)
        parts.append(data.edge_embeddings.flatten())

        # 3. Num edges (normalised by max_edges)
        parts.append((data.num_edges / M).astype(np.float32))

        # 4. Is placed
        parts.append(self.is_placed.astype(np.float32))

        # 5. Edge connected status
        parts.append(self.edge_connected.flatten().astype(np.float32))

        # 6. Assembly adjacency
        parts.append(self.assembly_adj.flatten())

        # 7. Step normalised
        parts.append(np.array([self.step_count / self.max_steps], dtype=np.float32))

        return np.concatenate(parts)

    # ------------------------------------------------------------------
    # Action masking
    # ------------------------------------------------------------------

    def action_masks(self) -> np.ndarray:
        """
        Returns boolean mask of shape (total_actions,).

        Valid iff:
          1. piece is NOT placed
          2. anchor IS placed
          3. anchor_edge < anchor's num_edges
          4. piece_edge < piece's num_edges
          5. anchor_edge is not already connected
        """
        N = self.N
        M = self.max_edges
        data = self.puzzle_data
        mask = np.zeros(self.total_actions, dtype=bool)

        # Precompute free edges for each placed piece
        placed_free: Dict[int, list] = {}
        for a in range(N):
            if not self.is_placed[a]:
                continue
            free = []
            for e in range(data.num_edges[a]):
                if not self.edge_connected[a, e]:
                    free.append(e)
            if free:
                placed_free[a] = free

        # Build mask
        for p in range(N):
            if self.is_placed[p]:
                continue
            p_edges = range(data.num_edges[p])
            for a, free_edges in placed_free.items():
                for ae in free_edges:
                    for pe in p_edges:
                        action_id = self.encode_action(p, a, ae, pe)
                        mask[action_id] = True

        return mask

    # ------------------------------------------------------------------
    # Check connection correctness
    # ------------------------------------------------------------------

    def _check_connection(self, piece: int, anchor: int,
                          anchor_edge: int, piece_edge: int) -> Tuple[bool, float]:
        """
        Check if connecting piece's edge to anchor's edge is correct.

        Returns:
            is_correct: whether this is a ground-truth match
            edge_sim:   cosine similarity of the two edge embeddings
        """
        data = self.puzzle_data

        # Ground truth: anchor's edge `anchor_edge` should connect to
        # the piece that is its neighbour on that edge
        expected_match = data.edge_match_map.get((anchor, anchor_edge))
        is_correct = False
        if expected_match is not None:
            expected_piece, expected_edge = expected_match
            is_correct = (piece == expected_piece and piece_edge == expected_edge)

        # Edge similarity
        edge_sim = float(np.dot(
            data.edge_embeddings[anchor, anchor_edge],
            data.edge_embeddings[piece, piece_edge],
        ))

        return is_correct, edge_sim

    def _auto_connect(self, piece: int) -> int:
        """
        After placing a piece, check if any of its other edges
        match already-placed neighbours. Auto-connect them.

        Returns number of bonus correct connections.
        """
        data = self.puzzle_data
        bonus = 0

        for k in range(data.num_edges[piece]):
            if self.edge_connected[piece, k]:
                continue  # already connected (the primary connection)

            # What piece should be on this edge?
            match = data.edge_match_map.get((piece, k))
            if match is None:
                continue

            neighbor, neighbor_edge = match
            if not self.is_placed[neighbor]:
                continue  # neighbour not placed yet

            if self.edge_connected[neighbor, neighbor_edge]:
                continue  # neighbour's edge already used

            # Auto-connect!
            self.edge_connected[piece, k] = True
            self.edge_connected[neighbor, neighbor_edge] = True
            self.assembly_adj[piece, neighbor] = 1.0
            self.assembly_adj[neighbor, piece] = 1.0
            self.num_correct_connections += 1
            self.total_connections += 1
            bonus += 1

        return bonus

    # ------------------------------------------------------------------
    # Core env methods
    # ------------------------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        if self.new_puzzle_each_reset or self.puzzle_data is None:
            if seed is not None:
                self.generator.rng = np.random.RandomState(seed)
            self.puzzle_data = self.generator.generate()

        N = self.N
        M = self.max_edges

        # Reset state
        self.is_placed = np.zeros(N, dtype=bool)
        self.edge_connected = np.zeros((N, M), dtype=bool)
        self.assembly_adj = np.zeros((N, N), dtype=np.float32)
        self.step_count = 0
        self.num_correct_connections = 0
        self.total_connections = 0

        # Auto-place piece 0
        self.is_placed[0] = True

        obs = self._get_obs()
        info = {"num_placed": 1, "num_correct_connections": 0}
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        piece, anchor, anchor_edge, piece_edge = self.decode_action(action)
        self.step_count += 1

        data = self.puzzle_data
        info: Dict[str, Any] = {
            "action": {
                "piece": piece, "anchor": anchor,
                "anchor_edge": anchor_edge, "piece_edge": piece_edge,
            },
        }

        # --- Validate ---
        valid = True
        reason = ""

        if self.is_placed[piece]:
            valid, reason = False, "piece_already_placed"
        elif not self.is_placed[anchor]:
            valid, reason = False, "anchor_not_placed"
        elif anchor_edge >= data.num_edges[anchor]:
            valid, reason = False, "anchor_edge_invalid"
        elif piece_edge >= data.num_edges[piece]:
            valid, reason = False, "piece_edge_invalid"
        elif self.edge_connected[anchor, anchor_edge]:
            valid, reason = False, "anchor_edge_occupied"

        if not valid:
            info["valid"] = False
            info["reason"] = reason
            obs = self._get_obs()
            truncated = self.step_count >= self.max_steps
            return obs, -0.1, False, truncated, info

        # --- Check correctness ---
        is_correct, edge_sim = self._check_connection(
            piece, anchor, anchor_edge, piece_edge
        )

        # --- Place piece ---
        self.is_placed[piece] = True
        self.edge_connected[anchor, anchor_edge] = True
        self.edge_connected[piece, piece_edge] = True
        self.assembly_adj[piece, anchor] = 1.0
        self.assembly_adj[anchor, piece] = 1.0
        self.total_connections += 1
        if is_correct:
            self.num_correct_connections += 1

        # Auto-connect any other matching edges
        bonus_connections = self._auto_connect(piece)

        # --- Reward ---
        reward = 0.0

        # 1. Primary edge match
        if is_correct:
            reward += 1.0
            info["edge_match"] = "correct"
        else:
            reward -= 0.5
            info["edge_match"] = "wrong"

        # 2. Bonus for auto-connections
        reward += 0.5 * bonus_connections

        # 3. Completion
        num_placed = int(self.is_placed.sum())
        terminated = num_placed == self.N
        if terminated:
            # Total correct edges vs total possible edges
            total_edges = int(data.adj_matrix.sum()) // 2
            accuracy = self.num_correct_connections / max(total_edges, 1)
            reward += 5.0 * accuracy
            info["final_accuracy"] = accuracy
            info["correct_connections"] = self.num_correct_connections
            info["total_edges"] = total_edges

        truncated = (not terminated) and (self.step_count >= self.max_steps)

        info["valid"] = True
        info["is_correct"] = is_correct
        info["edge_similarity"] = edge_sim
        info["num_placed"] = num_placed
        info["bonus_connections"] = bonus_connections
        info["num_correct_connections"] = self.num_correct_connections

        obs = self._get_obs()
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self):
        """Text rendering of assembly state."""
        N = self.N
        data = self.puzzle_data

        placed = [i for i in range(N) if self.is_placed[i]]
        unplaced = [i for i in range(N) if not self.is_placed[i]]

        print(f"\n--- Irregular Assembly (step {self.step_count}) ---")
        print(f"Placed: {placed}")
        if unplaced:
            print(f"Unplaced: {unplaced}")

        # Show connections
        connections = []
        for i in range(N):
            for j in range(i + 1, N):
                if self.assembly_adj[i, j] > 0:
                    # Check if this is a correct connection
                    correct = data.adj_matrix[i, j] > 0
                    mark = "✓" if correct else "✗"
                    connections.append(f"  {i}──{j} {mark}")
        if connections:
            print("Connections:")
            for c in connections:
                print(c)

        total_edges = int(data.adj_matrix.sum()) // 2
        print(f"Correct connections: {self.num_correct_connections}/{total_edges}")
        print()


# ------------------------------------------------------------------
# Quick self-test
# ------------------------------------------------------------------

if __name__ == "__main__":
    env = IrregularPuzzleEnv(num_pieces=9, seed=42)
    obs, info = env.reset()
    print(f"Obs shape: {obs.shape}  (expected: {env.obs_size})")
    print(f"Action space: {env.action_space}")
    print(f"Total actions: {env.total_actions}")
    print(f"Max edges: {env.max_edges}")

    mask = env.action_masks()
    valid = np.where(mask)[0]
    print(f"Valid actions after auto-place: {len(valid)}")

    env.render()

    # Take random valid actions
    for step in range(8):
        mask = env.action_masks()
        valid = np.where(mask)[0]
        if len(valid) == 0:
            print("No valid actions")
            break
        action = np.random.choice(valid)
        p, a, ae, pe = env.decode_action(action)
        print(f"Step {step+1}: piece {p} edge {pe} → anchor {a} edge {ae}")
        obs, reward, term, trunc, info = env.step(action)
        print(f"  reward={reward:.2f}  correct={info.get('is_correct')}  "
              f"bonus={info.get('bonus_connections', 0)}")
        if term:
            print(f"Complete! Accuracy: {info.get('final_accuracy', 0):.3f}")
            env.render()
            break
